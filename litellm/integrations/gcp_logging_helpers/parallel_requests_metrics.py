"""The stdout parallel-request metric line, in the shape both its writer and its reader agree on.

These lines are parsed back out of Cloud Logging as measurements, so they go through URL encoding.
A key alias is caller-controlled, and a raw newline in one would let a caller write a forged second
line that a reader would then mistake for a real counter update for another key.
"""

import re
from datetime import datetime
from typing import Final, Literal, NamedTuple
from urllib.parse import quote, unquote

from pydantic import TypeAdapter

_METRIC_FIELD_SAFE_CHARS: Final = "-._~"

_OPERATION: Final[TypeAdapter[Literal["increment", "decrement"]]] = TypeAdapter(
    Literal["increment", "decrement"]
)

_METRICS_LOG_PATTERN: Final = re.compile(
    r"^\[METRICS\] Emitting parallel_requests metric: "
    r"token=(?P<token>[^,\r\n]+), "
    r"key_alias=(?P<key_alias>[^,\r\n]+), "
    r"previous_count=(?P<previous_count>-?\d+), "
    r"current_count=(?P<current_count>-?\d+), "
    r"operation=(?P<operation>increment|decrement), "
    r"timestamp=(?P<timestamp>[^,\r\n]+)$"
)

_UNKNOWN_FIELD: Final = "None"


class ParallelRequestsMetric(NamedTuple):
    token: str
    key_alias: str | None
    previous_count: int
    current_count: int
    operation: Literal["increment", "decrement"]
    timestamp: float


def encode_metric_field(value: object) -> str:
    """Percent-encode a field so it cannot introduce a delimiter or a line break."""
    if value is None:
        return _UNKNOWN_FIELD
    return quote(str(value), safe=_METRIC_FIELD_SAFE_CHARS)


def decode_optional_metric_field(value: str) -> str | None:
    return None if value == _UNKNOWN_FIELD else unquote(value)


def build_parallel_requests_metric_log_line(
    *,
    token: object,
    key_alias: object,
    previous_count: int,
    current_count: int,
    operation: Literal["increment", "decrement"],
    timestamp: object,
) -> str:
    return (
        "[METRICS] Emitting parallel_requests metric: "
        f"token={encode_metric_field(token)}, "
        f"key_alias={encode_metric_field(key_alias)}, "
        f"previous_count={previous_count}, "
        f"current_count={current_count}, "
        f"operation={operation}, "
        f"timestamp={encode_metric_field(timestamp)}"
    )


def _parse_metric_timestamp(value: str) -> float:
    decoded: Final = unquote(value)
    try:
        return float(decoded)
    except ValueError:
        return datetime.fromisoformat(decoded.replace("Z", "+00:00")).timestamp()


def parse_parallel_requests_metric_log_line(payload: str) -> ParallelRequestsMetric | None:
    """Parse one metric line, or None when it is not exactly one well-formed line.

    ``fullmatch`` against a pattern whose fields exclude newlines is what rejects a forged
    payload, so a reader never accepts a line some other log statement padded or prefixed.
    """
    match: Final = _METRICS_LOG_PATTERN.fullmatch(payload.strip())
    if not match:
        return None
    try:
        return ParallelRequestsMetric(
            token=unquote(match.group("token")),
            key_alias=decode_optional_metric_field(match.group("key_alias")),
            previous_count=int(match.group("previous_count")),
            current_count=int(match.group("current_count")),
            operation=_OPERATION.validate_python(match.group("operation")),
            timestamp=_parse_metric_timestamp(match.group("timestamp")),
        )
    except ValueError:
        return None
