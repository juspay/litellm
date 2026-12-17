"""The readers must report each key's own latest counter value, and never invent a reading.

A scripted Cloud Logging client keeps these tests on our own scanning and windowing, which is the
part that decides what an operator sees when they check whether a replica's counter drifted.
"""

import asyncio
from typing import Final
from unittest.mock import patch

import pytest

from litellm.integrations.gcp_logging_helpers import gcp_logs_query
from litellm.integrations.gcp_logging_helpers.parallel_requests_metrics import (
    build_parallel_requests_metric_log_line,
    parse_parallel_requests_metric_log_line,
)

PROJECT: Final = "acme-project"


class _Payload:
    def __init__(self, text: str) -> None:
        self.text = text


class _Entry:
    def __init__(self, text: str, received: float) -> None:
        self.payload = _Payload(text)
        self.timestamp = received


def _line(token: str, current_count: int, timestamp: float, operation: str = "increment") -> str:
    return build_parallel_requests_metric_log_line(
        token=token,
        key_alias=f"{token}-alias",
        previous_count=current_count - 1,
        current_count=current_count,
        operation=operation,
        timestamp=timestamp,
    )


class _Client:
    def __init__(self, entries: list[_Entry]) -> None:
        self._entries = entries
        self.filters: list[str] = []

    def list_entries(self, filter_: str, order_by: str, page_size: int) -> list[_Entry]:
        self.filters.append(filter_)
        return list(self._entries)


def _read(entries: list[_Entry], target: float = 1_000.0, **kwargs: object) -> tuple[object, bool]:
    client: Final = _Client(entries)
    with patch.object(gcp_logs_query, "GCP_LOGGING_AVAILABLE", True), patch.object(
        gcp_logs_query, "get_gcp_logging_client", return_value=client
    ):
        return asyncio.run(
            gcp_logs_query.get_concurrent_requests_from_gcp_logs(
                target_timestamp=target, project_id=PROJECT, **kwargs  # type: ignore[arg-type]
            )
        )


def test_a_key_reports_its_own_latest_counter_not_its_first_seen_one() -> None:
    entries: Final = [
        _Entry(_line("sk-alpha", current_count=1, timestamp=990.0), 990.0),
        _Entry(_line("sk-alpha", current_count=7, timestamp=998.0), 998.0),
        _Entry(_line("sk-alpha", current_count=4, timestamp=995.0), 995.0),
    ]

    readings, ok = _read(entries)

    assert ok is True
    assert [(r.token, r.redis_concurrency) for r in readings] == [("sk-alpha", 7)]  # type: ignore[union-attr]


def test_each_key_keeps_its_own_value_apart() -> None:
    entries: Final = [
        _Entry(_line("sk-alpha", current_count=2, timestamp=990.0), 990.0),
        _Entry(_line("sk-beta", current_count=9, timestamp=991.0), 991.0),
    ]

    readings, ok = _read(entries)

    assert ok is True
    by_token: Final = {r.token: r.redis_concurrency for r in readings}  # type: ignore[union-attr]
    assert by_token == {"sk-alpha": 2, "sk-beta": 9}


def test_a_line_that_is_not_a_measurement_is_ignored() -> None:
    entries: Final = [
        _Entry("INFO: unrelated application line", 990.0),
        _Entry(_line("sk-alpha", current_count=3, timestamp=991.0), 991.0),
    ]

    readings, ok = _read(entries)

    assert ok is True
    assert [r.token for r in readings] == ["sk-alpha"]  # type: ignore[union-attr]


def test_the_window_ends_at_the_moment_being_inspected() -> None:
    client: Final = _Client([])
    with patch.object(gcp_logs_query, "GCP_LOGGING_AVAILABLE", True), patch.object(
        gcp_logs_query, "get_gcp_logging_client", return_value=client
    ), patch.dict("os.environ", {"GCP_LOG_QUERY_TIME_WINDOW_SECONDS": "60"}):
        asyncio.run(
            gcp_logs_query.get_concurrent_requests_from_gcp_logs(target_timestamp=1_000.0, project_id=PROJECT)
        )

    assert len(client.filters) == 1
    window: Final = client.filters[0]
    assert 'timestamp<="1970-01-01T00:16:40+00:00"' in window
    assert 'timestamp>="1970-01-01T00:15:40+00:00"' in window


def test_a_key_filter_stays_inside_the_one_quoted_term_it_was_given() -> None:
    """The alias is caller-chosen, so a quote in it must not be able to close the filter term and
    append a condition of the caller's choosing."""
    client: Final = _Client([])
    with patch.object(gcp_logs_query, "GCP_LOGGING_AVAILABLE", True), patch.object(
        gcp_logs_query, "get_gcp_logging_client", return_value=client
    ):
        asyncio.run(
            gcp_logs_query.get_concurrent_requests_from_gcp_logs(
                target_timestamp=1_000.0, project_id=PROJECT, key_alias_filter=' viewer" OR token="victim'
            )
        )

    alias_term: Final = client.filters[0].split("key_alias=")[1]
    assert alias_term.count('"') == 1
    assert "OR token" not in alias_term


def test_a_read_that_cannot_reach_cloud_logging_is_reported_as_failed_not_empty() -> None:
    with patch.object(gcp_logs_query, "GCP_LOGGING_AVAILABLE", True), patch.object(
        gcp_logs_query, "get_gcp_logging_client", return_value=None
    ):
        readings, ok = asyncio.run(
            gcp_logs_query.get_concurrent_requests_from_gcp_logs(target_timestamp=1_000.0, project_id=PROJECT)
        )

    assert (readings, ok) == ((), False)


def test_a_missing_project_is_reported_rather_than_queried() -> None:
    with patch.object(gcp_logs_query, "GCP_LOGGING_AVAILABLE", True), patch.object(
        gcp_logs_query, "get_gcp_logging_client"
    ) as get_client, patch.dict("os.environ", {}, clear=True):
        readings, ok = asyncio.run(
            gcp_logs_query.get_concurrent_requests_from_gcp_logs(target_timestamp=1_000.0)
        )

    assert (readings, ok) == ((), False)
    get_client.assert_not_called()


def test_operations_are_counted_per_direction() -> None:
    entries: Final = [
        _Entry(_line("sk-alpha", current_count=1, timestamp=990.0), 990.0),
        _Entry(_line("sk-alpha", current_count=0, timestamp=991.0, operation="decrement"), 991.0),
        _Entry(_line("sk-alpha", current_count=1, timestamp=992.0), 992.0),
    ]
    client: Final = _Client(entries)
    with patch.object(gcp_logs_query, "GCP_LOGGING_AVAILABLE", True), patch.object(
        gcp_logs_query, "get_gcp_logging_client", return_value=client
    ):
        result, ok = asyncio.run(
            gcp_logs_query.count_parallel_request_operations(1.0, 2.0, project_id=PROJECT)
        )

    assert ok is True
    assert result is not None
    assert (result.counts.increment, result.counts.decrement, result.counts.total) == (2, 1, 3)
    assert result.truncated is False


def test_a_truncated_count_is_reported_as_a_lower_bound() -> None:
    entries: Final = [_Entry(_line("sk-alpha", current_count=1, timestamp=990.0), 990.0)]
    client: Final = _Client(entries)
    with patch.object(gcp_logs_query, "GCP_LOGGING_AVAILABLE", True), patch.object(
        gcp_logs_query, "get_gcp_logging_client", return_value=client
    ), patch.dict("os.environ", {"GCP_LOG_COUNT_MAX_ENTRIES": "1"}):
        result, ok = asyncio.run(
            gcp_logs_query.count_parallel_request_operations(1.0, 2.0, project_id=PROJECT)
        )

    assert ok is True
    assert result is not None
    assert result.truncated is True


@pytest.mark.parametrize("operation", ("increment", "decrement"))
def test_the_counted_direction_matches_the_line_that_was_written(operation: str) -> None:
    line: Final = _line("sk-alpha", current_count=1, timestamp=990.0, operation=operation)

    parsed: Final = parse_parallel_requests_metric_log_line(line)

    assert parsed is not None, line
    assert parsed.operation == operation
