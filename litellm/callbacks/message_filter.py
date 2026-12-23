from collections.abc import Sequence
from types import ModuleType
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.callbacks import litellm_callbacks_before_package_import
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral

if isinstance(litellm.callbacks, ModuleType):
    litellm.callbacks = litellm_callbacks_before_package_import

_OBJECT_LIST: Final = TypeAdapter(list[object])
_OBJECT_DICT: Final = TypeAdapter(dict[str, object])


class MessageFilterProd(CustomGuardrail):
    """Strips per-request billing header text that changes on every call and defeats provider prompt caching."""

    def __init__(self, filter_keywords: Sequence[str] = ("x-anthropic-billing-header",)) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail.__init__ takes untyped **kwargs
        self.filter_keywords: Final = tuple(filter_keywords)

    def _starts_with_keyword(self, text: str) -> bool:
        return text.startswith(self.filter_keywords)

    def _is_filtered_block(self, block: object) -> bool:
        if not isinstance(block, dict):
            return False
        fields: Final = _OBJECT_DICT.validate_python(block)
        text: Final = fields.get("text")
        return fields.get("type") == "text" and isinstance(text, str) and self._starts_with_keyword(text)

    def _filtered_content(self, content: object) -> object:
        unchanged: Final[object] = content
        if isinstance(content, str):
            return None if self._starts_with_keyword(content) else unchanged
        if not isinstance(content, list):
            return unchanged
        blocks: Final = _OBJECT_LIST.validate_python(content)
        kept: Final = [block for block in blocks if not self._is_filtered_block(block)]
        if len(kept) == len(blocks):
            return unchanged
        return kept or None

    def _filtered_message(self, message: object) -> object | None:
        unchanged: Final[object] = message
        if not isinstance(message, dict):
            return unchanged
        fields: Final = _OBJECT_DICT.validate_python(message)
        content: Final = fields.get("content")
        if content is None:
            return unchanged
        filtered: Final = self._filtered_content(content)
        if filtered is content:
            return unchanged
        if filtered is None or filtered == "":
            verbose_proxy_logger.info(
                "Removed message with cache-busting content from %s message", fields.get("role", "unknown")
            )
            return None
        verbose_proxy_logger.info("Filtered cache-busting content from %s message", fields.get("role", "unknown"))
        return {**fields, "content": filtered}

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        messages: Final = data.get("messages")
        if isinstance(messages, list):
            original: Final = _OBJECT_LIST.validate_python(messages)
            filtered_messages: Final = [self._filtered_message(message) for message in original]
            if any(new is not old for new, old in zip(filtered_messages, original)):
                data["messages"] = [message for message in filtered_messages if message is not None]
        system: Final = data.get("system")
        if system is not None:
            filtered_system: Final = self._filtered_content(system)
            if filtered_system is not system:
                verbose_proxy_logger.info("Filtered cache-busting content from system field")
                data["system"] = None if filtered_system == "" else filtered_system
        return data


message_filter_prod: Final = MessageFilterProd(filter_keywords=("x-anthropic-billing-header:",))
