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
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

_SKIPPED_ROLES: Final = frozenset({"system", "developer"})


class StickyPolicy(BaseModel):
    """``routing_strategy_args`` of ``sticky-least-busy`` and ``sticky-least-busy-weighted``. ``weighted``
    comes from the strategy name: each deployment's ``model_info.sticky_weight`` then scales its share
    of the ring and divides its load. ``dynamic_imbalance_thresholds`` overrides the threshold for a
    group with that many healthy deployments."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    imbalance_threshold: float = Field(default=1.5, gt=0)
    virtual_nodes: int = Field(default=150, ge=1, le=10_000)
    dynamic_imbalance_thresholds: Mapping[PositiveInt, PositiveFloat] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    weighted: bool = False

    def threshold_for(self, deployment_count: int) -> float:
        return self.dynamic_imbalance_thresholds.get(deployment_count, self.imbalance_threshold)

    def virtual_nodes_for(self, weight: float) -> int:
        """Per-mille integer math, so every pod derives the same ring for the same weights."""
        return max(1, (self.virtual_nodes * round(weight * 1000)) // 1000)


class _WeightedModelInfo(TypedDict, total=False):
    sticky_weight: ReadOnly[object]


class _WeightedDeployment(TypedDict, total=False):
    model_info: ReadOnly[_WeightedModelInfo | None]


_WEIGHTED_DEPLOYMENT: Final = TypeAdapter(_WeightedDeployment)
_WEIGHT: Final[TypeAdapter[float]] = TypeAdapter(PositiveFloat)


class _BackendModelInfo(TypedDict, total=False):
    sticky_load_key: ReadOnly[object]
    capacity_pool_id: ReadOnly[object]
    load_key: ReadOnly[object]


class _BackendParams(TypedDict, total=False):
    model: ReadOnly[object]
    api_base: ReadOnly[object]


class _BackendDeployment(TypedDict, total=False):
    model_info: ReadOnly[_BackendModelInfo | None]
    litellm_params: ReadOnly[_BackendParams | None]


_BACKEND_DEPLOYMENT: Final = TypeAdapter(_BackendDeployment)


def _key_part(value: object) -> str | None:
    text: Final = "" if value is None else str(value).strip().rstrip("/")
    return text or None


def load_key(deployment: Mapping[str, object], deployment_id: str) -> str:
    """The capacity a deployment draws on, so deployments in different model groups that reach one
    backend share one in-flight count. An explicit ``sticky_load_key``, ``capacity_pool_id`` or
    ``load_key`` in ``model_info`` wins, then the backend's model and ``api_base``, then the id."""
    try:
        parsed: Final = _BACKEND_DEPLOYMENT.validate_python(deployment)
    except ValidationError:
        return f"deployment:{deployment_id}"
    model_info: Final = parsed.get("model_info") or _BackendModelInfo()
    params: Final = parsed.get("litellm_params") or _BackendParams()
    explicit: Final = (
        _key_part(model_info.get("sticky_load_key"))
        or _key_part(model_info.get("capacity_pool_id"))
        or _key_part(model_info.get("load_key"))
    )
    if explicit is not None:
        return f"explicit:{explicit}"
    model: Final = _key_part(params.get("model"))
    api_base: Final = _key_part(params.get("api_base"))
    if model is not None and api_base is not None:
        return f"backend:{hashlib.sha256(f'{model}|{api_base}'.encode()).hexdigest()}"
    return f"deployment:{deployment_id}"


def backend_model(deployment: Mapping[str, object]) -> str | None:
    try:
        params: Final = _BACKEND_DEPLOYMENT.validate_python(deployment).get("litellm_params") or _BackendParams()
    except ValidationError:
        return None
    return _key_part(params.get("model"))


def backend_api_base(deployment: Mapping[str, object]) -> str | None:
    try:
        params: Final = _BACKEND_DEPLOYMENT.validate_python(deployment).get("litellm_params") or _BackendParams()
    except ValidationError:
        return None
    return _key_part(params.get("api_base"))


def _weight(deployment: Mapping[str, object]) -> float:
    try:
        model_info: Final = _WEIGHTED_DEPLOYMENT.validate_python(deployment).get("model_info") or _WeightedModelInfo()
        return _WEIGHT.validate_python(model_info.get("sticky_weight", 1.0))
    except ValidationError:
        return 1.0


def deployment_weights(policy: StickyPolicy, deployments: Sequence[Mapping[str, object]]) -> tuple[float, ...]:
    """Each deployment's ``model_info.sticky_weight`` when weighted, 1 when unweighted or not a positive
    number. It must come from static config so every pod builds the same ring."""
    if not policy.weighted:
        return (1.0,) * len(deployments)
    return tuple(_weight(deployment) for deployment in deployments)


def _hash(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")


def _points(deployment_id: str, virtual_nodes: int) -> tuple[tuple[int, str], ...]:
    return tuple((_hash(f"{deployment_id}:{index}"), deployment_id) for index in range(virtual_nodes))


@lru_cache(maxsize=256)
def _ring(node_counts: frozenset[tuple[str, int]]) -> tuple[tuple[int, ...], tuple[str, ...]]:
    points: Final = sorted(chain.from_iterable(_points(deployment_id, count) for deployment_id, count in node_counts))
    return tuple(point for point, _ in points), tuple(owner for _, owner in points)


def ring_owner(deployment_ids: Sequence[str], node_counts: Sequence[int], key: str) -> str:
    """The deployment whose ring point comes first at or after ``key``'s hash, wrapping around. A
    deployment's points are ``{id}:0`` up to its node count, so a higher weight only adds points."""
    hashes, owners = _ring(frozenset(zip(deployment_ids, node_counts, strict=True)))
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


def preferred_index(policy: StickyPolicy, deployment_ids: Sequence[str], weights: Sequence[float], key: str) -> int:
    node_counts: Final = tuple(policy.virtual_nodes_for(weight) for weight in weights)
    return deployment_ids.index(ring_owner(deployment_ids, node_counts, key))


def reference_load(loads: Sequence[float]) -> float:
    """The mean of the group's average and minimum load, which a few busy outliers cannot inflate."""
    return (sum(loads) / len(loads) + min(loads)) / 2


def overloaded(policy: StickyPolicy, loads: Sequence[float], index: int) -> bool:
    """Whether ``index`` carries at least the group's threshold times the reference load, floored at 1."""
    return loads[index] >= policy.threshold_for(len(loads)) * max(reference_load(loads), 1.0)
