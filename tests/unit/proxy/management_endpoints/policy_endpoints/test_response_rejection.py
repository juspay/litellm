import pytest
from fastapi import HTTPException

from litellm.proxy.management_endpoints.policy_endpoints.response_rejection import (
    RESPONSE_REJECTION_GUARDRAIL_NAME,
    RESPONSE_REJECTION_MESSAGE,
    build_response_rejection_guardrail,
    find_rejection_phrase,
)


@pytest.mark.parametrize(
    ("texts", "phrase"),
    [
        (["Sorry, I CAN'T HELP WITH THAT today."], "i can't help with that"),
        (["Here is the answer.", "As an AI, I cannot do this."], "as an ai, i cannot"),
        (["Here is the forecast for tomorrow."], None),
        (["", "I'm happy to help with that."], None),
    ],
)
def test_find_rejection_phrase_matches_known_refusals_case_insensitively(texts: list[str], phrase: str | None) -> None:
    assert find_rejection_phrase(texts) == phrase


@pytest.mark.asyncio
async def test_a_refusing_response_is_blocked_with_the_matched_phrase() -> None:
    guardrail = build_response_rejection_guardrail()

    with pytest.raises(HTTPException) as blocked:
        await guardrail.apply_guardrail({"texts": ["That's not something I can help with."]}, {}, "response")

    assert blocked.value.status_code == 400
    assert blocked.value.detail == {
        "error": RESPONSE_REJECTION_MESSAGE,
        "guardrail": RESPONSE_REJECTION_GUARDRAIL_NAME,
        "detection_info": {"matched_phrase": "that's not something i can help with", "input_type": "response"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("texts", "input_type"),
    [
        (["Here is the forecast for tomorrow."], "response"),
        (["I can't help with that, says the user."], "request"),
    ],
)
async def test_other_responses_and_every_request_pass_through(texts: list[str], input_type: str) -> None:
    guardrail = build_response_rejection_guardrail()
    inputs = {"texts": texts}

    assert await guardrail.apply_guardrail(inputs, {}, input_type) is inputs
