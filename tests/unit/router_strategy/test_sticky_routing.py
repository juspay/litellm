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
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.router_strategy.sticky_routing import (
    StickyPolicy,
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
    assert ring_owner(IDS, 20, key) == _fork_ring_owner(IDS, 20, key)


def test_removing_a_deployment_moves_only_the_conversations_it_held() -> None:
    keys: Final = [f"conversation-{index}" for index in range(300)]
    before: Final = {key: ring_owner(IDS, 150, key) for key in keys}
    after: Final = {key: ring_owner(IDS[:2], 150, key) for key in keys}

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
    key: Final = next(f"k{index}" for index in range(1000) if ring_owner(IDS, 20, f"k{index}") == "dep-a")

    assert preferred_index(policy, IDS, key) == 0
    assert overloaded(policy, loads, 0) is not stays


def _key_owned_by(deployment_id: str, virtual_nodes: int = 150) -> str:
    return next(
        key
        for key in (sticky_key([{"role": "user", "content": f"q{index}"}], None) for index in range(1000))
        if key is not None and ring_owner(IDS, virtual_nodes, key) == deployment_id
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
    expected: Final = ring_owner(IDS, 20, sticky_key(_conversation("hello", 0), None) or "")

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
