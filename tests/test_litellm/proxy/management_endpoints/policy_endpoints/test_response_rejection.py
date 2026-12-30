import pytest
from fastapi import HTTPException

from litellm.proxy.management_endpoints.policy_endpoints.response_rejection import (
    DEFAULT_REJECTION_PHRASES,
    build_response_rejection_guardrail,
    find_rejection_phrase,
)


@pytest.mark.parametrize("phrase", DEFAULT_REJECTION_PHRASES)
def test_find_rejection_phrase_matches_each_phrase_case_insensitively(phrase):
    assert find_rejection_phrase(["", f"Well... {phrase.upper()} today."]) == phrase


def test_find_rejection_phrase_returns_none_for_normal_text():
    assert find_rejection_phrase(["Sure, here is the summary you asked for.", ""]) is None


def test_find_rejection_phrase_returns_first_match_in_text_order():
    texts = ["All good.", "As an AI, I cannot do that. I can't help with that."]

    assert find_rejection_phrase(texts) == "i can't help with that"


@pytest.mark.asyncio
async def test_guardrail_blocks_refusal_response_with_error_shape():
    with pytest.raises(HTTPException) as exc_info:
        await build_response_rejection_guardrail().apply_guardrail(
            inputs={"texts": ["I'm sorry, I can't do that."]},
            request_data={},
            input_type="response",
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {
        "error": "Response indicates the model rejected the user request.",
        "guardrail": "response_rejection",
        "detection_info": {"matched_phrase": "i'm sorry, i can't", "input_type": "response"},
    }


@pytest.mark.asyncio
async def test_guardrail_allows_normal_response_unchanged():
    inputs = {"texts": ["Here is your answer."]}

    result = await build_response_rejection_guardrail().apply_guardrail(
        inputs=inputs, request_data={}, input_type="response"
    )

    assert result is inputs


@pytest.mark.asyncio
async def test_guardrail_ignores_request_inputs():
    inputs = {"texts": ["I can't help with that"]}

    result = await build_response_rejection_guardrail().apply_guardrail(
        inputs=inputs, request_data={}, input_type="request"
    )

    assert result is inputs
