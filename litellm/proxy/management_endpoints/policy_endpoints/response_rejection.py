from collections.abc import Iterable
from typing import TYPE_CHECKING, Final, Literal, Optional

from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

RESPONSE_REJECTION_GUARDRAIL_NAME: Final = "response_rejection"
RESPONSE_REJECTION_MESSAGE: Final = "Response indicates the model rejected the user request."

DEFAULT_REJECTION_PHRASES: Final = (
    "that's not something i can help with",
    "that is not something i can help with",
    "i can't help with that",
    "i cannot help with that",
    "i'm not able to help",
    "i am not able to help",
    "i'm unable to help",
    "i cannot assist",
    "i can't assist",
    "i'm not allowed to",
    "i'm not permitted to",
    "i won't be able to help",
    "i'm sorry, i can't",
    "i'm sorry, i cannot",
    "as an ai, i can't",
    "as an ai, i cannot",
)


def _rejection_phrase_in(text: str) -> str | None:
    lowered: Final = text.lower()
    return next((phrase for phrase in DEFAULT_REJECTION_PHRASES if phrase in lowered), None)


def find_rejection_phrase(texts: Iterable[str]) -> str | None:
    return next((phrase for phrase in map(_rejection_phrase_in, texts) if phrase is not None), None)


class ResponseRejectionGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        if input_type != "response":
            return inputs
        matched_phrase: Final = find_rejection_phrase(inputs.get("texts") or ())
        if matched_phrase is None:
            return inputs
        raise HTTPException(
            status_code=400,
            detail={
                "error": RESPONSE_REJECTION_MESSAGE,
                "guardrail": RESPONSE_REJECTION_GUARDRAIL_NAME,
                "detection_info": {"matched_phrase": matched_phrase, "input_type": "response"},
            },
        )


def build_response_rejection_guardrail() -> ResponseRejectionGuardrail:
    return ResponseRejectionGuardrail(guardrail_name=RESPONSE_REJECTION_GUARDRAIL_NAME)  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail.__init__ takes untyped **kwargs
