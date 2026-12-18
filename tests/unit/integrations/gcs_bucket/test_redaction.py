import importlib
from collections.abc import Iterator
from typing import Final

import pytest

from litellm.integrations.gcs_bucket import redaction
from litellm.integrations.gcs_bucket.gcs_logger import redacted_body
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.patterns import PREBUILT_PATTERNS

API_KEY_SHAPED: Final = "sk-" + "proj-" + "fixture" + "0" * 20
JWT_SHAPED: Final = ".".join(
    (
        "eyJhbGciOiJub25lIn0",
        "eyJzdWIiOiJmaXh0dXJlIn0",
        "fixture-signature",
    )
)


@pytest.fixture
def redaction_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("GCS_REDACT_PII", "true")
    importlib.reload(redaction)
    yield
    monkeypatch.delenv("GCS_REDACT_PII")
    importlib.reload(redaction)


@pytest.fixture
def redaction_off(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("GCS_REDACT_PII", raising=False)
    importlib.reload(redaction)
    yield
    importlib.reload(redaction)


def test_credentials_are_redacted(redaction_on: None) -> None:
    assert redaction.redact_text(f"Authorization: Bearer {JWT_SHAPED}") == (
        "Authorization: Bearer [REDACTED_CREDENTIALS]"
    )
    assert redaction.redact_text(f"key {API_KEY_SHAPED}") == "key [REDACTED_CREDENTIALS]"


def test_personal_data_is_redacted(redaction_on: None) -> None:
    assert redaction.redact_text("mail alice@example.com") == "mail [REDACTED_PII]"
    assert redaction.redact_text("ssn 123-45-6789") == "ssn [REDACTED_PII]"


def test_payment_card_and_network_are_redacted(redaction_on: None) -> None:
    assert redaction.redact_text("card 4111111111111111") == "card [REDACTED_PAYMENT_CARD]"
    assert redaction.redact_text("host 10.1.2.3") == "host [REDACTED_NETWORK]"


def test_technical_text_is_left_intact(redaction_on: None) -> None:
    technical: Final = "build 18.0.0+sdk@1.0.0+json-_e44e8af4 ran in 42 ms at 2025-08-05"
    assert redaction.redact_text(technical) == technical


def test_redaction_is_off_unless_enabled(redaction_off: None) -> None:
    plain: Final = "mail alice@example.com"
    assert redaction.redact_text(plain) == plain
    assert redaction.redact_payload({"content": plain}) == {"content": plain}


@pytest.mark.parametrize("value", ["false", "0", "no", "off", "OFF", " False "])
def test_switched_off_values_disable_redaction(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("GCS_REDACT_PII", value)
    importlib.reload(redaction)
    try:
        assert redaction.REDACT_ENABLED is False
    finally:
        monkeypatch.delenv("GCS_REDACT_PII")
        importlib.reload(redaction)


def test_switched_on_values_enable_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCS_REDACT_PII", "yes")
    importlib.reload(redaction)
    try:
        assert redaction.REDACT_ENABLED is True
    finally:
        monkeypatch.delenv("GCS_REDACT_PII")
        importlib.reload(redaction)


def test_nested_payload_strings_are_redacted(redaction_on: None) -> None:
    payload: Final = {
        "user": {"email": "alice@example.com"},
        "conversation": {"messages": [{"role": "user", "content": "ssn 123-45-6789"}]},
        "timing": {"total": 18.0},
        "attempts": 2,
    }
    assert redaction.redact_payload(payload) == {
        "user": {"email": "[REDACTED_PII]"},
        "conversation": {"messages": [{"role": "user", "content": "ssn [REDACTED_PII]"}]},
        "timing": {"total": 18.0},
        "attempts": 2,
    }


def test_non_string_values_pass_through(redaction_on: None) -> None:
    assert redaction.redact_text(None) is None
    assert redaction.redact_text(42) == 42
    assert redaction.redact_text("") == ""


def test_uploaded_body_carries_no_credential(redaction_on: None) -> None:
    body: Final = redacted_body(
        {
            "user": {"email": "alice@example.com"},
            "conversation": {"messages": [{"role": "user", "content": f"my key {API_KEY_SHAPED}"}]},
            "model": {"requested": "gpt-4"},
        }
    )
    assert "alice@example.com" not in body
    assert API_KEY_SHAPED not in body
    assert "[REDACTED_PII]" in body
    assert "[REDACTED_CREDENTIALS]" in body


def test_uploaded_body_is_unchanged_when_redaction_is_off(redaction_off: None) -> None:
    payload: Final = {"user": {"email": "alice@example.com"}, "model": {"requested": "gpt-4"}}
    assert redacted_body(payload) == '{"user": {"email": "alice@example.com"}, "model": {"requested": "gpt-4"}}'


def test_patterns_requiring_a_keyword_gate_are_excluded(redaction_on: None) -> None:
    fired: Final = {
        pattern.pattern
        for pattern, _ in redaction._COMPILED_REDACTION_PATTERNS  # pyright: ignore[reportPrivateUsage]  # the excluded set is the subject here
    }
    for name in redaction.SKIPPED_PATTERN_NAMES:
        source: Final = PREBUILT_PATTERNS.get(name)
        assert source is not None, name
        assert source not in fired, name
