"""FREE_MODELS lets an operator waive budgets for named models whatever their configured price.

Port of the fork's free-model budget bypass (tracker ordinal 22). The fork's companion change, the
`/models/{id}` discovery bypass, is already upstream and is pinned here so a regression shows up.
"""

from typing import Final
from unittest.mock import MagicMock

import pytest

import litellm
from litellm.proxy._types import LiteLLM_UserTable, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    FREE_MODELS_ENV,
    common_checks,
    free_models_from_env,
    is_model_cost_zero,
    request_skips_budget_checks,
)
from litellm.proxy.auth.fallback_budget import is_token_within_budget_for_model
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router

_PAID: Final = "paid-model"
_OTHER_PAID: Final = "other-paid-model"
_ZERO_COST: Final = "on-prem-model"


@pytest.fixture
def router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": _PAID,
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "sk-test",
                    "input_cost_per_token": 0.00001,
                    "output_cost_per_token": 0.00003,
                },
            },
            {
                "model_name": _OTHER_PAID,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-test",
                    "input_cost_per_token": 0.000001,
                    "output_cost_per_token": 0.000003,
                },
            },
            {
                "model_name": _ZERO_COST,
                "litellm_params": {
                    "model": "ollama/llama2",
                    "api_base": "http://localhost:11434",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
        ]
    )


@pytest.fixture
def proxy_logging() -> ProxyLogging:
    logging_obj = ProxyLogging(user_api_key_cache=None)

    async def _no_alert(*_args: object, **_kwargs: object) -> None:
        return None

    logging_obj.budget_alerts = _no_alert
    return logging_obj


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", frozenset()),
        (" , ,", frozenset()),
        ("paid-model", frozenset({"paid-model"})),
        (" paid-model , other-paid-model ,", frozenset({"paid-model", "other-paid-model"})),
    ],
)
def test_free_models_env_is_split_on_commas_and_trimmed(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: frozenset[str]
) -> None:
    monkeypatch.setenv(FREE_MODELS_ENV, raw)
    assert free_models_from_env() == expected


def test_a_paid_model_is_charged_until_it_is_listed_as_free(monkeypatch: pytest.MonkeyPatch, router: Router) -> None:
    monkeypatch.delenv(FREE_MODELS_ENV, raising=False)
    assert is_model_cost_zero(_PAID, router) is False

    monkeypatch.setenv(FREE_MODELS_ENV, _PAID)
    assert is_model_cost_zero(_PAID, router) is True
    assert is_model_cost_zero(_OTHER_PAID, router) is False


def test_a_listed_model_is_free_even_without_a_router(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FREE_MODELS_ENV, _PAID)
    assert is_model_cost_zero(_PAID, None) is True
    assert is_model_cost_zero(_OTHER_PAID, None) is False


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        ([_PAID], True),
        ([_PAID, _ZERO_COST], True),
        ([_PAID, _OTHER_PAID], False),
        ([], True),
    ],
)
def test_a_model_list_is_free_only_when_every_entry_is_listed_or_zero_cost(
    monkeypatch: pytest.MonkeyPatch, router: Router, models: list[str], expected: bool
) -> None:
    monkeypatch.setenv(FREE_MODELS_ENV, _PAID)
    assert is_model_cost_zero(models, router) is expected


@pytest.mark.parametrize("route", ["/models/paid-model", "/v1/models/paid-model", "/v1/models/org/paid-model"])
def test_model_detail_routes_skip_budgets_without_free_models(
    monkeypatch: pytest.MonkeyPatch, router: Router, route: str
) -> None:
    monkeypatch.delenv(FREE_MODELS_ENV, raising=False)
    assert request_skips_budget_checks(route=route, model=_PAID, llm_router=router) is True


def test_inference_on_a_listed_model_skips_budgets(monkeypatch: pytest.MonkeyPatch, router: Router) -> None:
    monkeypatch.delenv(FREE_MODELS_ENV, raising=False)
    assert request_skips_budget_checks(route="/v1/chat/completions", model=_PAID, llm_router=router) is False

    monkeypatch.setenv(FREE_MODELS_ENV, _PAID)
    assert request_skips_budget_checks(route="/v1/chat/completions", model=_PAID, llm_router=router) is True


async def _over_budget_user_checks(router: Router, proxy_logging: ProxyLogging, model: str) -> bool:
    return await common_checks(
        request_body={"model": model},
        team_object=None,
        user_object=LiteLLM_UserTable(user_id="over-budget-user", spend=100.0, max_budget=50.0),
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route="/v1/chat/completions",
        llm_router=router,
        proxy_logging_obj=proxy_logging,
        valid_token=UserAPIKeyAuth(token="test-token", user_id="over-budget-user"),
        request=MagicMock(),
    )


@pytest.mark.asyncio
async def test_an_over_budget_user_may_still_call_a_listed_model(
    monkeypatch: pytest.MonkeyPatch, router: Router, proxy_logging: ProxyLogging
) -> None:
    monkeypatch.setenv(FREE_MODELS_ENV, _PAID)
    assert await _over_budget_user_checks(router, proxy_logging, _PAID) is True


@pytest.mark.asyncio
async def test_an_over_budget_user_is_refused_an_unlisted_model(
    monkeypatch: pytest.MonkeyPatch, router: Router, proxy_logging: ProxyLogging
) -> None:
    monkeypatch.setenv(FREE_MODELS_ENV, _PAID)
    with pytest.raises(litellm.BudgetExceededError) as exc_info:
        _ = await _over_budget_user_checks(router, proxy_logging, _OTHER_PAID)
    assert exc_info.value.max_budget == 50.0


@pytest.mark.asyncio
async def test_an_exhausted_key_may_fall_back_to_a_listed_model_but_not_a_paid_one(
    monkeypatch: pytest.MonkeyPatch, router: Router
) -> None:
    monkeypatch.setenv(FREE_MODELS_ENV, _PAID)
    exhausted_key: Final = UserAPIKeyAuth(token="exhausted", spend=10.0, max_budget=5.0)

    assert await is_token_within_budget_for_model(model=_PAID, valid_token=exhausted_key, llm_router=router) is True
    assert (
        await is_token_within_budget_for_model(model=_OTHER_PAID, valid_token=exhausted_key, llm_router=router)
        is False
    )


@pytest.mark.parametrize(
    ("listed", "requested"), [(" Paid-Model ", "paid-model"), ("paid-model", "PAID-MODEL"), ("paid-model", " paid-model ")]
)
def test_free_models_are_matched_ignoring_case(
    monkeypatch: pytest.MonkeyPatch, router: Router, listed: str, requested: str
) -> None:
    monkeypatch.setenv(FREE_MODELS_ENV, listed)

    assert is_model_cost_zero(requested, router) is True
    assert is_model_cost_zero([requested, _OTHER_PAID], router) is False
