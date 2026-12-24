"""Redaction of personal data and credentials in GCS log payloads.

The patterns come from the content filter guardrail, so the proxy has one definition of what a
credential or an identity number looks like. The guardrail patterns are written for blocking, where a
nearby keyword such as ``cvv`` or ``account`` decides whether a numeric run is interesting. Redaction
has no keyword to lean on and sees every log line, so the patterns that need that gate are left out
here. The remaining set is the one the fork settled on, which keeps anchored credentials, strict card
shapes, network identifiers and anchor-gated personal data.

Redaction is opt in. ``GCS_REDACT_PII`` turns it on for any value other than ``false``, ``0``,
``no`` or ``off``, and the default is off so an upgrade never changes what an existing deployment
stores.
"""

import os
import re
from collections.abc import Mapping
from functools import reduce
from itertools import chain
from re import Pattern
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.patterns import (
    PATTERN_CATEGORIES,
    PATTERN_EXTRA_CONFIG,
    PREBUILT_PATTERNS,
)

REDACT_ENABLED: Final = os.getenv("GCS_REDACT_PII", "false").strip().lower() not in (
    "false",
    "0",
    "no",
    "off",
)

REDACTION_CATEGORIES: Final[tuple[str, ...]] = (
    "Credential Patterns",
    "Network Patterns",
    "Payment Card Patterns",
    "PII Patterns",
    "EU PII Patterns",
    "Singapore PII Patterns",
    "Brazilian PII Patterns",
    "Canadian PII Patterns",
)

_CATEGORY_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Credential Patterns": "CREDENTIALS",
        "Network Patterns": "NETWORK",
        "Payment Card Patterns": "PAYMENT_CARD",
        "PII Patterns": "PII",
        "EU PII Patterns": "EU_PII",
        "Singapore PII Patterns": "SINGAPORE_PII",
        "Brazilian PII Patterns": "BRAZILIAN_PII",
        "Canadian PII Patterns": "CANADIAN_PII",
    }
)

SKIPPED_PATTERN_NAMES: Final[frozenset[str]] = frozenset(
    {
        "aws_secret_key",
        "us_ssn_no_dash",
        "us_phone",
        "passport_us",
        "passport_uk",
        "passport_germany",
        "passport_france",
        "passport_netherlands",
        "passport_canada",
        "passport_india",
        "passport_australia",
        "passport_china",
        "passport_japan",
        "nl_bsn_contextual",
        "au_tfn",
        "au_abn",
        "au_medicare",
        "fr_nir",
        "eu_iban_enhanced",
        "fr_phone",
        "eu_vat",
        "eu_passport_generic",
        "fr_postal_code",
        "sg_nric",
        "sg_postal_code",
        "passport_singapore",
        "sg_uen",
        "br_cpf_unformatted",
        "br_phone_landline",
        "br_phone_mobile",
        "br_cep",
        "ca_ohip",
        "ca_on_drivers_licence",
        "ca_immigration_doc",
        "ca_bank_account",
    }
)

_SUPPLEMENTAL_PATTERNS: Final[tuple[tuple[Pattern[str], str], ...]] = (
    (re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"), "[REDACTED_CREDENTIALS]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_CREDENTIALS]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{35}\b"), "[REDACTED_CREDENTIALS]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED_CREDENTIALS]"),
    (re.compile(r"\bxox[pboars]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_CREDENTIALS]"),
    (
        re.compile(r"\b(?!BG|GB|NK|KN|TN|NT|ZZ)[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]?\b"),
        "[REDACTED_EU_PII]",
    ),
    (re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), "[REDACTED_INDIAN_PII]"),
    (re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"), "[REDACTED_NETWORK]"),
)


def _needs_keyword_gate(name: str) -> bool:
    return "keyword_pattern" in PATTERN_EXTRA_CONFIG.get(name, {})


def _compiled_category(category: str) -> tuple[tuple[Pattern[str], str], ...]:
    label: Final = _CATEGORY_LABELS.get(
        category,
        category.upper().replace(" ", "_").replace("(", "").replace(")", ""),
    )
    replacement: Final = f"[REDACTED_{label}]"
    return tuple(
        (re.compile(PREBUILT_PATTERNS[name], re.IGNORECASE), replacement)
        for name in PATTERN_CATEGORIES.get(category) or ()
        if name not in SKIPPED_PATTERN_NAMES and name in PREBUILT_PATTERNS and not _needs_keyword_gate(name)
    )


def _distinct(patterns: tuple[tuple[Pattern[str], str], ...]) -> tuple[tuple[Pattern[str], str], ...]:
    return tuple(dict.fromkeys(patterns))


def _patterns_of(category: str) -> tuple[tuple[Pattern[str], str], ...]:
    return _compiled_category(category)


_COMPILED_REDACTION_PATTERNS: Final[tuple[tuple[Pattern[str], str], ...]] = _distinct(
    tuple(chain.from_iterable(map(_patterns_of, REDACTION_CATEGORIES))) + _SUPPLEMENTAL_PATTERNS
)


def _substitute(text: str, pattern: tuple[Pattern[str], str]) -> str:
    return pattern[0].sub(pattern[1], text)


def _apply_redactions(text: str) -> str:
    return reduce(_substitute, _COMPILED_REDACTION_PATTERNS, text)


def redact_text(text: object) -> object:
    """Return ``text`` with credentials and personal data replaced, leaving anything else alone."""
    if not REDACT_ENABLED or not isinstance(text, str) or not text:
        return text
    return _apply_redactions(text)


_JSON_OBJECT_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def _redact_value(value: object) -> object:
    match value:
        case str():
            return redact_text(value)
        case dict():
            mapping: Final = _JSON_OBJECT_ADAPTER.validate_python(value)
            return {key: _redact_value(item) for key, item in mapping.items()}
        case list():
            return [_redact_value(item) for item in value]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]  # JSON array items arrive untyped
        case _:
            return value


def redact_payload(value: object) -> object:
    """Walk a JSON shaped payload and redact every string inside it."""
    if not REDACT_ENABLED:
        return value
    return _redact_value(value)


__all__ = [
    "REDACTION_CATEGORIES",
    "REDACT_ENABLED",
    "SKIPPED_PATTERN_NAMES",
    "redact_payload",
    "redact_text",
]
