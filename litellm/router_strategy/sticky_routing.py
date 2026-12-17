"""Conversation-sticky placement for the ``sticky-least-busy`` routing strategy.

Every turn of a conversation hashes to the same deployment, so a vLLM or SGLang node can reuse its KV
cache, until that deployment carries clearly more than the group's typical in-flight load. The ring
uses the same SHA-256 points as the fork's router, so a conversation lands where it did there.
"""

import hashlib
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from functools import lru_cache
from itertools import chain
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

_SKIPPED_ROLES: Final = frozenset({"system", "developer"})


class StickyPolicy(BaseModel):
    """``routing_strategy_args`` of ``sticky-least-busy``."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    imbalance_threshold: float = Field(default=1.5, gt=0)
    virtual_nodes: int = Field(default=150, ge=1, le=10_000)


def _hash(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")


def _points(deployment_id: str, virtual_nodes: int) -> tuple[tuple[int, str], ...]:
    return tuple((_hash(f"{deployment_id}:{index}"), deployment_id) for index in range(virtual_nodes))


@lru_cache(maxsize=256)
def _ring(deployment_ids: frozenset[str], virtual_nodes: int) -> tuple[tuple[int, ...], tuple[str, ...]]:
    points: Final = sorted(
        chain.from_iterable(_points(deployment_id, virtual_nodes) for deployment_id in deployment_ids)
    )
    return tuple(point for point, _ in points), tuple(owner for _, owner in points)


def ring_owner(deployment_ids: Sequence[str], virtual_nodes: int, key: str) -> str:
    """The deployment whose ring point comes first at or after ``key``'s hash, wrapping around."""
    hashes, owners = _ring(frozenset(deployment_ids), virtual_nodes)
    position: Final = bisect_left(hashes, _hash(key))
    return owners[position % len(owners)]


class _Part(TypedDict, total=False):
    type: ReadOnly[str]
    text: ReadOnly[str]


class _Message(TypedDict, total=False):
    role: ReadOnly[str]
    content: ReadOnly[str | Sequence[str | _Part] | None]


class _Metadata(TypedDict, total=False):
    user_api_key: ReadOnly[str | None]
    user_api_key_user_id: ReadOnly[str | None]


class _Identity(TypedDict, total=False):
    metadata: ReadOnly[_Metadata | None]
    user: ReadOnly[str | None]


_MESSAGES: Final = TypeAdapter(list[object])
_MESSAGE: Final = TypeAdapter(_Message)
_IDENTITY: Final = TypeAdapter(_Identity)


def _part_text(part: str | _Part) -> str | None:
    if isinstance(part, str):
        return part
    return part.get("text", "") if part.get("type") == "text" else None


def _text(content: str | Sequence[str | _Part] | None) -> str:
    if content is None or isinstance(content, str):
        return content or ""
    texts: Final = (_part_text(part) for part in content)
    return " ".join(text for text in texts if text is not None)


def _first_user_content(messages: Sequence[object]) -> str | None:
    """The first user message's text, skipping leading system and developer messages. A conversation
    that starts with any other role, or with a message we cannot read, has no stable identity."""
    for raw in messages:
        try:
            message = _MESSAGE.validate_python(raw)
        except ValidationError:
            return None
        role = message.get("role")
        if role == "user":
            return _text(message.get("content"))
        if role not in _SKIPPED_ROLES:
            return None
    return None


def user_identity(request_kwargs: Mapping[str, object] | None) -> str | None:
    """The caller's key or user id, so two users who open with the same question spread out."""
    try:
        identity: Final = _IDENTITY.validate_python(request_kwargs or {})
    except ValidationError:
        return None
    metadata: Final = identity.get("metadata") or _Metadata()
    candidates: Final = (metadata.get("user_api_key"), metadata.get("user_api_key_user_id"), identity.get("user"))
    return next((candidate for candidate in candidates if candidate), None)


def sticky_key(messages: object, user_id: str | None) -> str | None:
    """A hash that stays the same on every turn of one user's conversation, or None when the request
    has no first user message to anchor on."""
    try:
        listed: Final = _MESSAGES.validate_python(messages)
    except ValidationError:
        return None
    first: Final = _first_user_content(listed)
    if first is None:
        return None
    anchored: Final = f"{user_id}:{first}" if user_id else first
    return hashlib.sha256(anchored.encode("utf-8")).hexdigest()


def sticky_index(policy: StickyPolicy, deployment_ids: Sequence[str], loads: Sequence[int], key: str) -> int | None:
    """The index of ``key``'s deployment while its load is under ``imbalance_threshold`` times the
    reference load, the mean of the average and the minimum (floored at 1), else None."""
    preferred: Final = deployment_ids.index(ring_owner(deployment_ids, policy.virtual_nodes, key))
    reference: Final = max((sum(loads) / len(loads) + min(loads)) / 2, 1.0)
    return preferred if loads[preferred] < policy.imbalance_threshold * reference else None
