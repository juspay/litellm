from collections.abc import Mapping
from typing import Final


def _usage_details(usage_object: Mapping[str, object] | None) -> Mapping[str, object]:
    details: Final = (usage_object or {}).get("prompt_tokens_details")
    return details if isinstance(details, Mapping) else {}


def reported_cache_read_tokens(usage_object: Mapping[str, object] | None) -> int | None:
    """Cache-read tokens from a logged usage object, or None when the provider reported none.

    None and 0 mean different things on a spend log row. None is a provider that says
    nothing about caching, a vLLM server started without
    ``--enable-prompt-tokens-details`` or a stream sent without
    ``stream_options.include_usage``. 0 is a provider that reported a genuine miss.
    Folding them together makes an un-instrumented deployment look like a cache that
    never hits.

    Anthropic writes a top-level ``cache_read_input_tokens``; OpenAI-compatible
    providers (moonshotai, openai, deepseek, etc.) write
    ``prompt_tokens_details.cached_tokens``.
    """
    explicit: Final = (usage_object or {}).get("cache_read_input_tokens")
    if isinstance(explicit, (int, float)):
        return int(explicit)
    cached: Final = _usage_details(usage_object).get("cached_tokens")
    return int(cached) if isinstance(cached, (int, float)) else None


def extract_cache_read_tokens(usage_object: Mapping[str, object] | None) -> int:
    """Cache-read tokens for cost arithmetic, where an unreported count is worth nothing.

    The one owner of this normalization: callers hand over the usage object rather
    than threading a count that could disagree with it. Spend log rows read
    `reported_cache_read_tokens` instead, which keeps the unreported case apart from 0.
    """
    return reported_cache_read_tokens(usage_object) or 0  # MUT


def extract_cache_creation_tokens(usage_object: Mapping[str, object] | None) -> int:
    """Cache-write tokens from a logged usage object, whatever shape recorded them.

    Anthropic writes a top-level ``cache_creation_input_tokens``; OpenAI-compatible
    providers (kimi-k2 etc.) write ``prompt_tokens_details.cache_write_tokens`` or
    ``prompt_tokens_details.cache_creation_tokens``, and vLLM served with
    ``--enable-prompt-tokens-details`` writes ``prompt_tokens_details.created_cache_tokens``.
    """
    explicit: Final = (usage_object or {}).get("cache_creation_input_tokens")
    if isinstance(explicit, (int, float)) and explicit:
        return int(explicit)
    details: Final = _usage_details(usage_object)
    written: Final = next(
        (
            value
            for value in (
                details.get("cache_write_tokens"),
                details.get("cache_creation_tokens"),
                details.get("created_cache_tokens"),
            )
            if isinstance(value, (int, float)) and value
        ),
        0,
    )
    return int(written)
