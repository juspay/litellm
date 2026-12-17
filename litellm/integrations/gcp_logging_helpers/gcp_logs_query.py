"""Reading the parallel-request metric lines back out of Cloud Logging.

Concurrency lives in Redis per worker, so a replica whose counter drifted has no local evidence of
it. Every acquire and release also writes a metric line to stdout, the platform collects those, and
these readers turn them back into counter readings keyed by token.

``google-cloud-logging`` is an optional dependency. Without it every reader reports that it read
nothing and why, rather than raising, so a deployment that does not enable this pays only a warning.
"""

import asyncio
import importlib.util
import os
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from functools import reduce
from itertools import islice
from types import MappingProxyType
from typing import Final, NamedTuple, Protocol, TypeVar

from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.integrations.gcp_logging_helpers.parallel_requests_metrics import (
    ParallelRequestsMetric,
    encode_metric_field,
    parse_parallel_requests_metric_log_line,
)

GCP_LOGGING_AVAILABLE: Final = importlib.util.find_spec("google.cloud.logging") is not None

_T = TypeVar("_T")

METRICS_MARKER_FILTER: Final = 'textPayload:"[METRICS] Emitting parallel_requests metric"'
_QUERY_TIMEOUT_SECONDS: Final = float(os.environ.get("GCP_LOG_QUERY_TIMEOUT_SECONDS", "10"))
_PAGE_SIZE: Final = 1000


class LogEntry(Protocol):
    """The parts of a Cloud Logging entry these readers depend on."""

    payload: object
    timestamp: object


class LogPage(Protocol):
    def list_entries(self, *, filter_: str, order_by: str, page_size: int) -> Iterable[LogEntry]: ...


class ConcurrencyReading(NamedTuple):
    """The counter value a token's most recent metric line reported."""

    token: str
    key_name: str
    key_alias: str | None
    redis_concurrency: int
    timestamp: float


class OperationCounts(NamedTuple):
    increment: int
    decrement: int

    @property
    def total(self) -> int:
        return self.increment + self.decrement


class OperationCount(NamedTuple):
    counts: OperationCounts
    truncated: bool


def _build_client(project_id: str | None) -> LogPage:
    """Construct the Cloud Logging client and read it as a page source.

    google-cloud-logging ships no type information, so the class arrives as an unknown and the
    client is only usable once ``TypeAdapter`` has checked it against the protocol we call.
    """
    module: Final = importlib.import_module("google.cloud.logging")
    return TypeAdapter(LogPage).validate_python(module.Client(project=project_id))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # google-cloud-logging ships no stubs


def get_gcp_logging_client(project_id: str | None = None) -> LogPage | None:
    """Build a Cloud Logging client, or None when the library is absent or credentials are missing."""
    if not GCP_LOGGING_AVAILABLE:
        verbose_proxy_logger.warning(
            "[gcp_logs_query] Cannot create a Cloud Logging client, google-cloud-logging is not installed"
        )
        return None
    verbose_proxy_logger.debug("[gcp_logs_query] Creating a Cloud Logging client for project %s", project_id)
    try:
        client: Final = _build_client(project_id)
    except Exception as e:  # noqa: BLE001  # the client raises anything from bad credentials to a network error, and none of it may escape a log read
        verbose_proxy_logger.error("[gcp_logs_query] Failed to create a Cloud Logging client: %s", e)
        return None
    verbose_proxy_logger.debug("[gcp_logs_query] Created a Cloud Logging client")
    return client


async def _run_blocking(fn: Callable[..., _T], *args: object) -> _T:
    """Run a blocking Cloud Logging call off the event loop, and stop waiting on it after a while.

    ``list_entries`` pages synchronously and can hang on a slow API call, which would freeze every
    request this worker is serving. The worker thread itself cannot be cancelled and may finish
    later; what matters is that the caller stops waiting.
    """
    return await asyncio.wait_for(asyncio.to_thread(fn, *args), timeout=_QUERY_TIMEOUT_SECONDS)


def _entry_text(entry: LogEntry) -> str | None:
    text: Final = getattr(entry.payload, "text", None)
    return text if isinstance(text, str) else None


def _parse_entry(entry: LogEntry) -> ParallelRequestsMetric | None:
    text: Final = _entry_text(entry)
    return None if text is None else parse_parallel_requests_metric_log_line(text)


def _scan_entries(client: LogPage, filter_str: str, max_entries: int, newest_first: bool) -> tuple[LogEntry, ...]:
    """At most ``max_entries`` entries, read lazily so a wide window cannot page without end."""
    pages: Final = client.list_entries(
        filter_=filter_str, order_by="timestamp desc" if newest_first else "timestamp asc", page_size=_PAGE_SIZE
    )
    entries: Final = tuple(islice(pages, max_entries))
    if len(entries) >= max_entries:
        verbose_proxy_logger.warning(
            "[gcp_logs_query] Hit the %s entry cap, so this reading is a lower bound", max_entries
        )
    return entries


def _window_filter(start_timestamp: float, end_timestamp: float, token: str | None, key_alias: str | None) -> str:
    terms: Final = (
        f'timestamp>="{datetime.fromtimestamp(start_timestamp, tz=timezone.utc).isoformat()}"',
        f'timestamp<="{datetime.fromtimestamp(end_timestamp, tz=timezone.utc).isoformat()}"',
        METRICS_MARKER_FILTER,
        *(f'textPayload:"token={encode_metric_field(token)}"' for _ in (token,) if token is not None),
        *(f'textPayload:"key_alias={encode_metric_field(key_alias)}"' for _ in (key_alias,) if key_alias is not None),
    )
    return " AND ".join(terms)


def _newest_of(held: ParallelRequestsMetric | None, candidate: ParallelRequestsMetric) -> ParallelRequestsMetric:
    return candidate if held is None or candidate.timestamp > held.timestamp else held


def _mount_metrics(entries: Iterable[LogEntry]) -> MappingProxyType[str, ParallelRequestsMetric]:
    """The newest metric line per token. Lines that are not measurements are skipped."""
    measured: Final = tuple(
        metric for metric in (_parse_entry(entry) for entry in entries) if metric is not None
    )
    return MappingProxyType(
        {
            token: reduce(_newest_of, (metric for metric in measured if metric.token == token))
            for token in {metric.token for metric in measured}
        }
    )


async def _read_window(
    start_timestamp: float,
    end_timestamp: float,
    project_id: str | None,
    token: str | None,
    key_alias: str | None,
    *,
    cap: int,
) -> tuple[LogEntry, ...] | None:
    """The metric entries in the window, or None when the read could not be made at all.

    A None return is deliberately distinct from an empty tuple: one means "there were no metric
    lines", the other means "we could not look", and an operator diagnosing a counter needs to know
    which.
    """
    if not GCP_LOGGING_AVAILABLE:
        verbose_proxy_logger.warning(
            "[gcp_logs_query] google-cloud-logging is not installed, so concurrency cannot be read from logs"
        )
        return None
    resolved_project: Final = project_id if project_id is not None else _project_id_from_env()
    if resolved_project is None:
        verbose_proxy_logger.error(
            "[gcp_logs_query] No Cloud project configured, set GOOGLE_CLOUD_PROJECT or GCP_PROJECT"
        )
        return None
    client: Final = await _run_blocking(get_gcp_logging_client, resolved_project)
    if client is None:
        return None
    return await _run_blocking(
        _scan_entries,
        client,
        _window_filter(start_timestamp, end_timestamp, token, key_alias),
        cap,
        True,
    )


def _max_entries(variable: str, default: int) -> int:
    return int(os.environ.get(variable, str(default)))


def _project_id_from_env() -> str | None:
    return os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT")


async def get_concurrent_requests_from_gcp_logs(
    target_timestamp: float,
    project_id: str | None = None,
    api_key_filter: str | None = None,
    key_alias_filter: str | None = None,
) -> tuple[tuple[ConcurrencyReading, ...], bool]:
    """Read each key's concurrency as of a moment, from the log lines just before it.

    The second field says whether the read happened, so a caller can tell no data from no answer.
    """
    window: Final = _max_entries("GCP_LOG_QUERY_TIME_WINDOW_SECONDS", 60)
    entries: Final = await _read_window(
        target_timestamp - window,
        target_timestamp,
        project_id,
        api_key_filter,
        key_alias_filter,
        cap=_max_entries("GCP_LOG_QUERY_MAX_ENTRIES", 15000),
    )
    if entries is None:
        return (), False
    return (
        tuple(
            ConcurrencyReading(
                token=metric.token,
                key_name=f"{metric.token[:16]}..." if len(metric.token) > 16 else metric.token,
                key_alias=metric.key_alias,
                redis_concurrency=metric.current_count,
                timestamp=metric.timestamp,
            )
            for metric in _mount_metrics(entries).values()
        ),
        True,
    )


async def count_parallel_request_operations(
    start_timestamp: float,
    end_timestamp: float,
    project_id: str | None = None,
    token_filter: str | None = None,
    key_alias_filter: str | None = None,
) -> tuple[OperationCount | None, bool]:
    """Count the acquire and release lines a window holds for a key.

    The ``truncated`` field reports whether the entry cap cut the scan short, so a caller does not
    present a partial count as the whole story.
    """
    cap: Final = _max_entries("GCP_LOG_COUNT_MAX_ENTRIES", 50000)
    entries: Final = await _read_window(
        start_timestamp, end_timestamp, project_id, token_filter, key_alias_filter, cap=cap
    )
    if entries is None:
        return None, False
    measured: Final = tuple(
        metric for metric in (_parse_entry(entry) for entry in entries) if metric is not None
    )
    counts: Final = OperationCounts(
        increment=sum(1 for metric in measured if metric.operation == "increment"),
        decrement=sum(1 for metric in measured if metric.operation == "decrement"),
    )
    return OperationCount(counts=counts, truncated=len(entries) >= cap), True
