import asyncio
import hashlib
from bisect import bisect_right
from collections import Counter
from typing import Final

import pytest
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm import Router
from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.router_strategy.sticky_routing import (
    StickyPolicy,
    deployment_weights,
    load_key,
    overloaded,
    preferred_index,
    ring_owner,
    sticky_key,
    user_identity,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import Choices, ModelResponse

GROUP: Final = "sticky-group"
IDS: Final = ("dep-a", "dep-b", "dep-c")
HEALTHY: Final = [{"model_info": {"id": deployment_id}} for deployment_id in IDS]


class _ModelInfo(TypedDict):
    id: ReadOnly[str]


class _Picked(TypedDict):
    model_info: ReadOnly[_ModelInfo]


_PICKED: Final = TypeAdapter(_Picked)


def _picked_id(deployment: object) -> str:
    return _PICKED.validate_python(deployment)["model_info"]["id"]


def _conversation(first: str, turns: int) -> list[AllMessageValues]:
    opening: Final[list[AllMessageValues]] = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": first},
    ]
    follow_up: Final[list[AllMessageValues]] = [
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "go on"},
    ]
    return opening + follow_up * turns


def _fork_ring_owner(deployment_ids: tuple[str, ...], virtual_nodes: int, key: str) -> str:
    ring: Final = sorted(
        (int(hashlib.sha256(f"{deployment_id}:{index}".encode()).hexdigest(), 16), deployment_id)
        for deployment_id in deployment_ids
        for index in range(virtual_nodes)  # comprehension-ok: the fork's ring, rebuilt as reference
    )
    position: Final = bisect_right(ring, (int(hashlib.sha256(key.encode()).hexdigest(), 16),))
    return ring[position % len(ring)][1]


def test_every_turn_of_a_conversation_gets_the_same_key() -> None:
    keys: Final = {sticky_key(_conversation("plan a trip", turns), "user-1") for turns in range(4)}
    assert len(keys) == 1
    assert None not in keys


def test_two_users_opening_with_the_same_question_get_different_keys() -> None:
    assert sticky_key(_conversation("hi", 0), "user-1") != sticky_key(_conversation("hi", 0), "user-2")
    assert sticky_key(_conversation("hi", 0), None) != sticky_key(_conversation("hello", 0), None)


def test_the_key_reads_the_text_parts_of_a_multimodal_first_message() -> None:
    multimodal: Final = [
        {"role": "developer", "content": "rules"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                "this",
            ],
        },
    ]
    assert sticky_key(multimodal, None) == sticky_key([{"role": "user", "content": "describe this"}], None)


@pytest.mark.parametrize(
    "messages",
    [None, [], "hello", [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "x"}], ["raw"]],
    ids=["none", "empty", "string", "assistant-first", "not-a-message"],
)
def test_a_request_without_an_opening_user_message_has_no_key(messages: object) -> None:
    assert sticky_key(messages, "user-1") is None


def test_the_callers_key_wins_over_their_user_id_and_the_user_field() -> None:
    assert user_identity({"metadata": {"user_api_key": "hashed", "user_api_key_user_id": "u"}, "user": "x"}) == "hashed"
    assert user_identity({"metadata": {"user_api_key_user_id": "u"}, "user": "x"}) == "u"
    assert user_identity({"user": "x"}) == "x"
    assert user_identity({}) is None


@pytest.mark.parametrize("key", [f"conversation-{index}" for index in range(40)])
def test_placement_matches_the_forks_ring(key: str) -> None:
    assert ring_owner(IDS, (20,) * 3, key) == _fork_ring_owner(IDS, 20, key)


def test_removing_a_deployment_moves_only_the_conversations_it_held() -> None:
    keys: Final = [f"conversation-{index}" for index in range(300)]
    before: Final = {key: ring_owner(IDS, (150,) * 3, key) for key in keys}
    after: Final = {key: ring_owner(IDS[:2], (150,) * 2, key) for key in keys}

    moved: Final = {key for key in keys if before[key] != after[key]}
    assert moved == {key for key in keys if before[key] == "dep-c"}
    assert moved


@pytest.mark.parametrize(
    ("loads", "threshold", "stays"),
    [
        ((0, 0, 0), 1.5, True),
        ((1, 0, 0), 1.5, True),
        ((2, 0, 0), 1.5, False),
        ((3, 4, 2), 1.5, True),
        ((3, 5, 1), 1.5, False),
        ((3, 5, 1), 2.0, True),
    ],
    ids=["idle", "under-floor", "over-floor", "under-blend", "at-blend", "looser-threshold"],
)
def test_a_conversation_stays_until_its_deployment_passes_the_threshold(
    loads: tuple[int, int, int], threshold: float, stays: bool
) -> None:
    policy: Final = StickyPolicy(imbalance_threshold=threshold, virtual_nodes=20)
    key: Final = next(f"k{index}" for index in range(1000) if ring_owner(IDS, (20,) * 3, f"k{index}") == "dep-a")

    assert preferred_index(policy, IDS, (1.0,) * 3, key) == 0
    assert overloaded(policy, loads, 0) is not stays


def _key_owned_by(deployment_id: str, virtual_nodes: int = 150) -> str:
    return next(
        key
        for key in (sticky_key([{"role": "user", "content": f"q{index}"}], None) for index in range(1000))
        if key is not None and ring_owner(IDS, (virtual_nodes,) * 3, key) == deployment_id
    )


def _start(handler: LeastBusyLoggingHandler, deployment_id: str, call_id: str) -> None:
    handler.log_pre_api_call(
        model="m",
        messages=[],
        kwargs={
            "litellm_params": {"metadata": {"model_group": GROUP}, "model_info": {"id": deployment_id}},
            "litellm_call_id": call_id,
        },
    )


def test_an_overloaded_sticky_deployment_hands_the_request_to_the_least_busy_one() -> None:
    ties: Final[list[tuple[int, ...]]] = []  # mutable-ok: records what the tie-break was offered

    def choose_last(indexes: tuple[int, ...]) -> int:
        ties.append(indexes)
        return indexes[-1]

    handler: Final = LeastBusyLoggingHandler(router_cache=DualCache(), stickiness=StickyPolicy(), choose=choose_last)
    key: Final = _key_owned_by("dep-a")

    def pick() -> str:
        return _picked_id(handler.get_available_deployments(GROUP, HEALTHY, sticky_key=key))

    assert pick() == "dep-a"
    _start(handler, "dep-a", "call-1")
    assert pick() == "dep-a"
    _start(handler, "dep-a", "call-2")
    assert pick() == "dep-c"
    assert ties == [(1, 2)]


@pytest.mark.asyncio
async def test_a_request_without_a_key_breaks_ties_with_the_chooser() -> None:
    handler: Final = LeastBusyLoggingHandler(
        router_cache=DualCache(), stickiness=StickyPolicy(), choose=lambda indexes: indexes[-1]
    )
    _start(handler, "dep-c", "call-1")

    picked: Final = await handler.async_get_available_deployments(GROUP, HEALTHY, sticky_key=None)

    assert _picked_id(picked) == "dep-b"


def test_plain_least_busy_ignores_the_key() -> None:
    handler: Final = LeastBusyLoggingHandler(router_cache=DualCache())

    picked: Final = handler.get_available_deployments(GROUP, HEALTHY, sticky_key=_key_owned_by("dep-c"))

    assert _picked_id(picked) == "dep-a"


def _router(routing_strategy_args: dict[str, object] | None = None) -> Router:
    return Router(
        model_list=[
            {
                "model_name": GROUP,
                "litellm_params": {"model": "openai/m", "api_key": "sk-test", "mock_response": deployment_id},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in IDS
        ],
        routing_strategy="sticky-least-busy",
        routing_strategy_args=routing_strategy_args or {},
    )


@pytest.mark.asyncio
async def test_a_sticky_router_keeps_a_conversation_and_spreads_different_ones() -> None:
    router: Final = _router()

    async def picked(messages: list[AllMessageValues]) -> str:
        return _picked_id(await router.async_get_available_deployment(GROUP, messages=messages, request_kwargs={}))

    one_conversation: Final = {await picked(_conversation("refactor this", turns)) for turns in range(5)}
    many: Final = Counter([await picked(_conversation(f"question {index}", 0)) for index in range(150)])

    assert len(one_conversation) == 1
    assert set(many) == set(IDS)


@pytest.mark.asyncio
async def test_a_sticky_router_completes_on_the_conversations_deployment() -> None:
    router: Final = _router({"virtual_nodes": 20})
    expected: Final = ring_owner(IDS, (20,) * 3, sticky_key(_conversation("hello", 0), None) or "")

    async def turn(turns: int) -> str:
        response = await router.acompletion(model=GROUP, messages=_conversation("hello", turns))
        for _ in range(10):
            await asyncio.sleep(0)
            await GLOBAL_LOGGING_WORKER.flush()
        assert isinstance(response, ModelResponse)
        choice = response.choices[0]
        assert isinstance(choice, Choices)
        return str(choice.message.content)

    assert [await turn(turns) for turns in range(3)] == [expected] * 3


def test_an_invalid_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="imbalance_threshold"):
        _ = _router({"imbalance_threshold": 0})


WEIGHTED: Final = StickyPolicy(weighted=True)


def _weighted_deployments(*weights: object) -> list[dict[str, object]]:
    return [
        {"model_info": {"id": deployment_id, "sticky_weight": weight}}
        for deployment_id, weight in zip(IDS, weights, strict=True)
    ]


def test_a_heavier_deployment_owns_a_proportional_share_of_conversations() -> None:
    keys: Final = [f"conversation-{index}" for index in range(900)]
    owners: Final = Counter(IDS[preferred_index(WEIGHTED, IDS, (2.0, 1.0, 1.0), key)] for key in keys)

    assert owners["dep-a"] > 1.6 * max(owners["dep-b"], owners["dep-c"])


def test_raising_a_weight_only_pulls_conversations_toward_that_deployment() -> None:
    keys: Final = [f"conversation-{index}" for index in range(300)]
    before: Final = {key: preferred_index(WEIGHTED, IDS, (1.0, 1.0, 1.0), key) for key in keys}
    after: Final = {key: preferred_index(WEIGHTED, IDS, (2.0, 1.0, 1.0), key) for key in keys}

    moved: Final = {key for key in keys if before[key] != after[key]}
    assert moved
    assert {after[key] for key in moved} == {0}


def test_an_unweighted_policy_ignores_configured_weights() -> None:
    deployments: Final = _weighted_deployments(4, 2, 1)

    assert deployment_weights(StickyPolicy(), deployments) == (1.0, 1.0, 1.0)
    assert deployment_weights(WEIGHTED, deployments) == (4.0, 2.0, 1.0)


@pytest.mark.parametrize("weight", ["heavy", 0, -2, None], ids=["text", "zero", "negative", "null"])
def test_a_weight_that_is_not_a_positive_number_counts_as_one(weight: object) -> None:
    assert deployment_weights(WEIGHTED, _weighted_deployments(weight, 3, 1)) == (1.0, 3.0, 1.0)


def test_a_tiny_weight_still_keeps_one_ring_point() -> None:
    assert WEIGHTED.virtual_nodes_for(0.0001) == 1
    assert WEIGHTED.virtual_nodes_for(2.5) == 375


def test_a_deployment_with_more_capacity_tolerates_more_load_before_rebalancing() -> None:
    key: Final = _key_owned_by("dep-a")

    def first_pick(policy: StickyPolicy, deployments: list[dict[str, object]]) -> str:
        handler = LeastBusyLoggingHandler(router_cache=DualCache(), stickiness=policy, choose=lambda found: found[0])
        _start(handler, "dep-a", "call-1")
        _start(handler, "dep-a", "call-2")
        return _picked_id(handler.get_available_deployments(GROUP, deployments, sticky_key=key))

    assert first_pick(WEIGHTED, _weighted_deployments(2, 1, 1)) == "dep-a"
    assert first_pick(StickyPolicy(), _weighted_deployments(2, 1, 1)) == "dep-b"


def test_rebalancing_picks_the_lowest_load_per_unit_of_capacity() -> None:
    handler: Final = LeastBusyLoggingHandler(
        router_cache=DualCache(), stickiness=WEIGHTED, choose=lambda found: found[0]
    )
    for call in range(3):
        _start(handler, "dep-a", f"a-{call}")
    _start(handler, "dep-b", "b-0")
    _start(handler, "dep-c", "c-0")

    picked: Final = handler.get_available_deployments(GROUP, _weighted_deployments(4, 1, 1), sticky_key=None)

    assert _picked_id(picked) == "dep-a"


@pytest.mark.parametrize(
    ("thresholds", "stays"),
    [({}, False), ({"3": 3.0}, True), ({"2": 3.0}, False)],
    ids=["default", "for-three-deployments", "for-another-size"],
)
def test_a_group_size_can_carry_its_own_imbalance_threshold(thresholds: dict[str, float], stays: bool) -> None:
    policy: Final = StickyPolicy.model_validate({"dynamic_imbalance_thresholds": thresholds})

    assert overloaded(policy, (2, 0, 0), 0) is not stays


@pytest.mark.parametrize("thresholds", [{"3": 0}, {"0": 2.0}, {"three": 2.0}], ids=["zero", "no-size", "not-a-size"])
def test_an_invalid_group_size_threshold_is_rejected(thresholds: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="dynamic_imbalance_thresholds"):
        _ = StickyPolicy.model_validate({"dynamic_imbalance_thresholds": thresholds})


@pytest.mark.asyncio
async def test_a_weighted_router_sends_more_conversations_to_the_heavier_deployment() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": GROUP,
                "litellm_params": {"model": "openai/m", "api_key": "sk-test", "mock_response": deployment_id},
                "model_info": {"id": deployment_id, "sticky_weight": weight},
            }
            for deployment_id, weight in zip(IDS, (3, 1, 1), strict=True)
        ],
        routing_strategy="sticky-least-busy-weighted",
    )

    async def picked(index: int) -> str:
        messages = _conversation(f"question {index}", 0)
        return _picked_id(await router.async_get_available_deployment(GROUP, messages=messages, request_kwargs={}))

    spread: Final = Counter([await picked(index) for index in range(300)])

    assert spread["dep-a"] > 2 * max(spread["dep-b"], spread["dep-c"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strategy", "fork_args"),
    [
        ("sticky-least-busy-redis", {"imbalance_threshold": 1.5, "virtual_nodes": 150, "cache_ttl": 600}),
        (
            "sticky-least-busy-weighted",
            {
                "imbalance_threshold": 1.5,
                "virtual_nodes": 150,
                "cache_ttl": 600,
                "observed_load_enabled": False,
                "observed_load_poll_interval": 5.0,
                "dynamic_imbalance_thresholds": {"2": 2.0, "3": 1.75},
            },
        ),
    ],
    ids=["redis-variant", "weighted"],
)
async def test_a_fork_router_config_still_loads_and_keeps_conversations_sticky(
    strategy: str, fork_args: dict[str, object]
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": GROUP,
                "litellm_params": {"model": "openai/m", "api_key": "sk-test", "mock_response": deployment_id},
                "model_info": {"id": deployment_id, "sticky_weight": 1},
            }
            for deployment_id in IDS
        ],
        routing_strategy=strategy,  # pyright: ignore[reportArgumentType]  # names as a config file spells them
        routing_strategy_args=fork_args,
    )

    async def picked(turns: int) -> str:
        messages = _conversation("keep me here", turns)
        return _picked_id(await router.async_get_available_deployment(GROUP, messages=messages, request_kwargs={}))

    assert len({await picked(turns) for turns in range(4)}) == 1


@pytest.mark.parametrize(
    ("model_info", "params", "expected"),
    [
        ({"sticky_load_key": " pool-1/ ", "capacity_pool_id": "p", "load_key": "l"}, {}, "explicit:pool-1"),
        ({"capacity_pool_id": "gpu-pool", "load_key": "l"}, {}, "explicit:gpu-pool"),
        ({"load_key": "legacy"}, {"model": "m", "api_base": "http://a"}, "explicit:legacy"),
        ({"sticky_load_key": "  "}, {}, "deployment:dep-a"),
        ({}, {"model": "hosted_vllm/qwen"}, "deployment:dep-a"),
    ],
    ids=["sticky-load-key", "capacity-pool", "load-key", "blank", "no-api-base"],
)
def test_a_load_key_prefers_explicit_pools_then_the_backend_then_the_deployment(
    model_info: dict[str, object], params: dict[str, object], expected: str
) -> None:
    assert load_key({"model_info": model_info, "litellm_params": params}, "dep-a") == expected


def test_deployments_reaching_one_backend_share_a_load_key_whatever_their_group() -> None:
    first: Final = load_key({"litellm_params": {"model": "hosted_vllm/qwen", "api_base": "http://vllm:8000/v1/"}}, "a")
    alias: Final = load_key({"litellm_params": {"model": "hosted_vllm/qwen", "api_base": "http://vllm:8000/v1"}}, "b")
    other: Final = load_key({"litellm_params": {"model": "hosted_vllm/qwen", "api_base": "http://vllm-2:8000/v1"}}, "c")

    assert first == alias
    assert first.startswith("backend:")
    assert other != first


class _SharedRedis:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}  # mutable-ok: the fake Redis keyspace

    def increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        self.counts[key] = max(0, self.counts.get(key, 0) + value)
        return self.counts[key]

    async def async_increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        return self.increment_with_floor(key, value, ttl)

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        return tuple(self.counts.get(key) for key in key_list)

    async def async_batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        return self.batch_get_counts(key_list)


def _backend(deployment_id: str, api_base: str) -> dict[str, object]:
    return {"model_info": {"id": deployment_id}, "litellm_params": {"model": "hosted_vllm/qwen", "api_base": api_base}}


def _pod(redis: _SharedRedis, policy: StickyPolicy) -> LeastBusyLoggingHandler:
    cache: Final = DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis)  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    return LeastBusyLoggingHandler(router_cache=cache, stickiness=policy, choose=lambda found: found[0])


def _call(group: str, deployment_id: str) -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {"model_group": group}, "model_info": {"id": deployment_id}},
        "litellm_call_id": f"{group}-{deployment_id}",
    }


@pytest.mark.parametrize(("policy", "shares"), [(WEIGHTED, True), (StickyPolicy(), False)], ids=["weighted", "plain"])
def test_a_backend_busy_through_another_group_counts_against_it_on_every_pod(
    policy: StickyPolicy, shares: bool
) -> None:
    redis: Final = _SharedRedis()
    serving_pod: Final = _pod(redis, policy)
    picking_pod: Final = _pod(redis, policy)
    _ = serving_pod.get_available_deployments("group-a", [_backend("a1", "http://vllm-x:8000")])
    serving_pod.log_pre_api_call(model="m", messages=[], kwargs=_call("group-a", "a1"))

    group_b: Final = [_backend("b1", "http://vllm-x:8000/"), _backend("b2", "http://vllm-y:8000")]
    busy: Final = picking_pod.get_available_deployments("group-b", group_b, sticky_key=None)

    assert _picked_id(busy) == ("b2" if shares else "b1")

    serving_pod.log_success_event(_call("group-a", "a1"), None, None, None)

    assert _picked_id(picking_pod.get_available_deployments("group-b", group_b, sticky_key=None)) == "b1"


def test_a_pick_held_for_another_group_counts_against_the_shared_backend() -> None:
    handler: Final = _pod(_SharedRedis(), WEIGHTED)
    _ = handler.get_available_deployments(
        "group-a", [_backend("a1", "http://vllm-x:8000")], reserve=True, call_id="held-call"
    )

    group_b: Final = [_backend("b1", "http://vllm-x:8000"), _backend("b2", "http://vllm-y:8000")]

    assert _picked_id(handler.get_available_deployments("group-b", group_b, sticky_key=None)) == "b2"
