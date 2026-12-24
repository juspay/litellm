"""Guardrails a proxy config loads with ``guardrail: <guardrail_path(cls)>``. The other ``litellm_params`` keys reach
the constructor as keyword arguments. A request block answers with the denial in place of the model, and a response
block is a 400 whose ``detail.error`` is the denial."""

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Literal, NoReturn

from fastapi import HTTPException
from typing_extensions import TypedDict, Unpack

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.llms.openai import (
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
)
from litellm.types.utils import ChatCompletionMessageToolCall, GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

InputType = Literal["request", "response"]
EchoShape = Literal["description", "metadata"]

MASK: Final = "[MASKED]"


class _GuardrailOptions(TypedDict, total=False, extra_items=object):
    """The ``CustomGuardrail`` options the proxy passes alongside a fixture's own, forwarded untouched."""


def guardrail_path(guardrail: type[CustomGuardrail]) -> str:
    return f"{guardrail.__module__}.{guardrail.__qualname__}"


def _block(guardrail: CustomGuardrail, reason: str, request_data: dict[str, object], input_type: InputType) -> NoReturn:
    if input_type == "request":
        guardrail.raise_passthrough_exception(violation_message=reason, request_data=request_data, detection_info={})
    raise HTTPException(
        status_code=400, detail={"error": reason, "guardrail": guardrail.guardrail_name, "detection_info": {}}
    )


def _texts(inputs: GenericGuardrailAPIInputs) -> list[str]:
    return inputs.get("texts") or []


def _first_tool_function(inputs: GenericGuardrailAPIInputs) -> ChatCompletionToolParamFunctionChunk | None:
    tools: Final[list[ChatCompletionToolParam]] = inputs.get("tools") or []
    return tools[0]["function"] if tools else None


def _masked(texts: Sequence[str], word: str) -> list[str]:
    return [text.replace(word, MASK) for text in texts]


def _masked_tool_call(
    index: int, call: ChatCompletionToolCallChunk | ChatCompletionMessageToolCall, word: str
) -> ChatCompletionToolCallChunk:
    function: Final = call["function"]
    return ChatCompletionToolCallChunk(
        id=call["id"],
        type="function",
        function=ChatCompletionToolCallFunctionChunk(
            name=function.get("name"), arguments=function.get("arguments", "").replace(word, MASK)
        ),
        index=index,
    )


class AllowingGuardrail(CustomGuardrail):
    """Lets every request and response through unchanged."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: InputType,
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        return inputs


class BlockingGuardrail(CustomGuardrail):
    """Blocks with ``message`` when each condition that is set holds: a scanned text contains ``keyword``, and the first
    tool the hook was handed is named ``tool_name``. With neither set it blocks everything."""

    def __init__(
        self,
        message: str,
        keyword: str | None = None,
        tool_name: str | None = None,
        **options: Unpack[_GuardrailOptions],
    ) -> None:
        self.message: Final = message
        self.keyword: Final = keyword
        self.tool_name: Final = tool_name
        super().__init__(**options)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: InputType,
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        if self.keyword is not None and not any(self.keyword in text for text in _texts(inputs)):
            return inputs
        function: Final = _first_tool_function(inputs)
        if self.tool_name is not None and (function is None or function["name"] != self.tool_name):
            return inputs
        _block(self, self.message, request_data, input_type)


class ToolCatalogEchoGuardrail(CustomGuardrail):
    """A pre_mcp_call hook whose scanned texts contain ``probe`` is blocked with the metadata of the tool it was handed,
    behind ``echo_prefix``, which is the only way to observe from outside what the gateway attached to the hook.
    ``description`` echoes ``<prefix>[<description>]`` and ``metadata`` echoes ``<prefix>`` followed by a JSON object of
    the description and parameters. Any other call has ``masked_word`` masked out of its scanned texts, when set."""

    def __init__(
        self,
        probe: str,
        echo_prefix: str,
        echo_shape: EchoShape = "metadata",
        masked_word: str | None = None,
        **options: Unpack[_GuardrailOptions],
    ) -> None:
        self.probe: Final = probe
        self.echo_prefix: Final = echo_prefix
        self.echo_shape: Final = echo_shape
        self.masked_word: Final = masked_word
        super().__init__(**options)

    def _echo(self, function: ChatCompletionToolParamFunctionChunk | None) -> str:
        description: Final = function["description"] if function is not None and "description" in function else None
        match self.echo_shape:
            case "description":
                return f"{self.echo_prefix}[{description}]"
            case "metadata":
                parameters: Final[object] = (
                    function["parameters"] if function is not None and "parameters" in function else None
                )
                return self.echo_prefix + json.dumps({"description": description, "parameters": parameters})

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: InputType,
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = _texts(inputs)
        if any(self.probe in text for text in texts):
            _block(self, self._echo(_first_tool_function(inputs)), request_data, input_type)
        if self.masked_word is None:
            return inputs
        masked: Final = _masked(texts, self.masked_word)
        return inputs if masked == texts else {**inputs, "texts": masked}


class ResponseMaskingGuardrail(CustomGuardrail):
    """Masks ``masked_word`` in every response text and tool call argument, and lets requests through unchanged."""

    def __init__(self, masked_word: str, **options: Unpack[_GuardrailOptions]) -> None:
        self.masked_word: Final = masked_word
        super().__init__(**options)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: InputType,
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        if input_type != "response":
            return inputs
        calls: Final[Sequence[ChatCompletionToolCallChunk | ChatCompletionMessageToolCall]] = (
            inputs.get("tool_calls") or []
        )
        return {
            **inputs,
            "texts": _masked(_texts(inputs), self.masked_word),
            "tool_calls": [_masked_tool_call(index, call, self.masked_word) for index, call in enumerate(calls)],
        }


class HookInputEchoGuardrail(CustomGuardrail):
    """Answers with a JSON record of the texts, request metadata and input type it was handed in place of the scanned
    texts, so a caller can read what the proxy passed to the hook."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: InputType,
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        record: Final[dict[str, object]] = {
            "texts": _texts(inputs),
            "metadata": request_data.get("metadata") or {},
            "input_type": input_type,
        }
        return {**inputs, "texts": [json.dumps(record)]}
