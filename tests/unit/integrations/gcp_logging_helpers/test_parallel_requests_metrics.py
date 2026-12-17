"""A key alias reaches the metric line from the caller, so it must not be able to escape it.

The line is parsed back out of Cloud Logging and read as a multi-instance counter, so a caller who
pads it with a line break could otherwise publish a counter update for a different key.
"""

from typing import Final

from litellm.integrations.gcp_logging_helpers.parallel_requests_metrics import (
    build_parallel_requests_metric_log_line,
    encode_metric_field,
    parse_parallel_requests_metric_log_line,
)

FORGED_LINE: Final = (
    "[METRICS] Emitting parallel_requests metric: "
    "token=victim-token, key_alias=victim-key, previous_count=0, "
    "current_count=999, operation=increment, timestamp=123.45"
)


def test_a_line_that_another_statement_prefixed_is_not_read_as_a_measurement() -> None:
    prefixed: Final = f"[gcp_logs_query] Counting parallel_requests operations key_alias_filter=viewer\n{FORGED_LINE}"

    assert parse_parallel_requests_metric_log_line(prefixed) is None


def test_a_caller_supplied_alias_cannot_publish_a_second_line() -> None:
    malicious_alias: Final = f"viewer\n{FORGED_LINE}"

    line: Final = build_parallel_requests_metric_log_line(
        token="real-token",
        key_alias=malicious_alias,
        previous_count=1,
        current_count=2,
        operation="increment",
        timestamp=456.78,
    )

    assert "\n" not in line
    parsed: Final = parse_parallel_requests_metric_log_line(line)
    assert parsed is not None, line
    assert (parsed.token, parsed.key_alias, parsed.current_count) == ("real-token", malicious_alias, 2)


def test_a_measurement_followed_by_trailing_text_is_not_read() -> None:
    assert parse_parallel_requests_metric_log_line(f"{FORGED_LINE} trailing junk") is None


def test_an_encoded_alias_cannot_smuggle_a_field_separator() -> None:
    """Without encoding, a comma in the alias would split it into an extra field, so the reader
    would no longer report the alias the caller set."""
    line: Final = build_parallel_requests_metric_log_line(
        token="real-token",
        key_alias="acme, current_count=999",
        previous_count=0,
        current_count=1,
        operation="increment",
        timestamp=123.45,
    )

    parsed: Final = parse_parallel_requests_metric_log_line(line)

    assert parsed is not None, line
    assert parsed.key_alias == "acme, current_count=999"
    assert parsed.current_count == 1


def test_an_encoded_filter_value_stays_one_value() -> None:
    malicious_filter: Final = f"viewer\n{FORGED_LINE}"

    encoded: Final = encode_metric_field(malicious_filter)

    assert "\n" not in encoded
    assert "," not in encoded
    assert "[METRICS]" not in encoded


def test_a_line_without_a_key_alias_round_trips_as_none() -> None:
    line: Final = build_parallel_requests_metric_log_line(
        token=None,
        key_alias=None,
        previous_count=0,
        current_count=0,
        operation="decrement",
        timestamp="2026-07-21T08:30:00+00:00",
    )

    parsed: Final = parse_parallel_requests_metric_log_line(line)

    assert parsed is not None, line
    assert parsed.token == "None"
    assert parsed.key_alias is None
    assert parsed.timestamp == 1784622600.0
