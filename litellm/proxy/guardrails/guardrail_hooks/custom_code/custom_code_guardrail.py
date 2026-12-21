"""
Custom code guardrail for LiteLLM.

This module provides a guardrail that executes user-defined Python-like code
to implement custom guardrail logic. The code runs in a sandboxed environment
with access to LiteLLM-provided primitives for common guardrail operations.

Example custom code (sync):

    def apply_guardrail(inputs, request_data, input_type):
        '''Block messages containing SSNs'''
        for text in inputs["texts"]:
            if regex_match(text, r"\\d{3}-\\d{2}-\\d{4}"):
                return block("Social Security Number detected")
        return allow()

Example custom code (async with HTTP):

    async def apply_guardrail(inputs, request_data, input_type):
        '''Call external moderation API'''
        for text in inputs["texts"]:
            response = await http_post(
                "https://api.example.com/moderate",
                body={"text": text}
            )
            if response["success"] and response["body"].get("flagged"):
                return block("Content flagged by moderation API")
        return allow()

Example: block when response rejects the user (input_type response only):

    Use RESPONSE_REJECTION_GUARDRAIL_CODE from .response_rejection_code — it
    checks response texts for phrases like "That's not something I can help with"
    and returns block() so the guardrail raises a block error.
"""

import asyncio
import datetime
import enum
import functools
import operator
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Type, cast

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import ModifyResponseException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel
from litellm.types.utils import GenericGuardrailAPIInputs

from .sandbox import build_sandbox_globals, compile_sandboxed

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


class CustomCodeGuardrailError(Exception):
    """Raised when custom code guardrail execution fails."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.details = details or {}


# Execution deadline shared by the live guardrail path and the admin /test
# endpoint so a pathological apply_guardrail cannot pin a worker either way.
_EXECUTION_TIMEOUT_SECONDS = 5

_PLAIN_SCALARS = (str, int, float, bool, type(None))
_NON_PLAIN = object()
_RAW_DICT_ITEMS = cast(
    Callable[[dict], Iterable],
    dict.items,
)


def _plain_datetime(value) -> object:
    tz = value.tzinfo
    if tz is None or type(tz) is datetime.timezone:
        return value
    try:
        offset = value.utcoffset()
    except Exception:
        return _NON_PLAIN
    if type(offset) is not datetime.timedelta:
        return _NON_PLAIN
    try:
        plain_tz = datetime.timezone(offset)
    except ValueError:
        return _NON_PLAIN
    return datetime.datetime(
        value.year,
        value.month,
        value.day,
        value.hour,
        value.minute,
        value.second,
        value.microsecond,
        tzinfo=plain_tz,
        fold=value.fold,
    )


def _plain_scalar(value) -> object:
    if type(value) in _PLAIN_SCALARS:
        return value
    if type(value) is datetime.datetime:
        return _plain_datetime(value)
    if isinstance(value, enum.Enum):
        enum_value = value.value
        if type(enum_value) in _PLAIN_SCALARS:
            return enum_value
        if type(enum_value) is datetime.datetime:
            return _plain_datetime(enum_value)
    return _NON_PLAIN


def _copy_plain_value(root) -> object:
    memo = {}
    root_box = []
    stack = [("copy", root, root_box.append)]

    while stack:
        frame = stack.pop()
        if frame[0] == "tuple":
            _, identity, items_buf, store = frame
            copied_tuple = tuple(items_buf)
            memo[identity] = copied_tuple
            store(copied_tuple)
            continue

        _, item, store = frame
        plain_scalar = _plain_scalar(item)
        if plain_scalar is not _NON_PLAIN:
            store(plain_scalar)
            continue
        identity = id(item)
        if identity in memo:
            store(memo[identity])
            continue
        if isinstance(item, dict):
            copied_dict = {}
            memo[identity] = copied_dict
            store(copied_dict)
            raw_items = tuple(_RAW_DICT_ITEMS(item))
            validated_pairs = tuple((_plain_scalar(key), value) for key, value in raw_items)
            if any(key is _NON_PLAIN for key, _ in validated_pairs):
                return _NON_PLAIN
            for plain_key, member_value in reversed(validated_pairs):
                stack.append(("copy", member_value, functools.partial(operator.setitem, copied_dict, plain_key)))
            continue
        if type(item) is list:
            copied_list = []
            memo[identity] = copied_list
            store(copied_list)
            for child in reversed(item):
                stack.append(("copy", child, copied_list.append))
            continue
        if type(item) is tuple:
            copied_items = []
            stack.append(("tuple", identity, copied_items, store))
            for element in reversed(item):
                stack.append(("copy", element, copied_items.append))
            continue
        return _NON_PLAIN

    return root_box[0] if root_box else _NON_PLAIN


def _filter_plain_metadata(metadata) -> Dict[str, object]:
    if not isinstance(metadata, Mapping):
        return {}
    copied_entries = (
        (key, _copy_plain_value(value))
        for key, value in metadata.items()
        if type(key) is str and key != "user_api_key_auth"
    )
    return {key: value for key, value in copied_entries if value is not _NON_PLAIN}


class CustomCodeCompilationError(CustomCodeGuardrailError):
    """Raised when custom code fails to compile."""


class CustomCodeExecutionError(CustomCodeGuardrailError):
    """Raised when custom code fails during execution."""


class CustomCodeExecutionTimeoutError(CustomCodeExecutionError):
    """Raised when custom code exceeds the execution deadline."""


class CustomCodeGuardrailConfigModel(GuardrailConfigModel):
    """Configuration parameters for the custom code guardrail."""

    custom_code: str
    """The Python-like code containing the apply_guardrail function."""


class CustomCodeGuardrail(CustomGuardrail):
    """
    Guardrail that executes user-defined Python-like code.

    The code runs in a RestrictedPython sandbox. The boundary is:
    - Blocked: imports, exec/eval, dunder attribute access, file I/O,
      subprocess. RestrictedPython's AST transformer rejects these at
      compile time.
    - Allowed: the injected primitive set (regex, JSON, text utilities,
      code detection) plus http_request/http_get/http_post, which reach the
      litellm pooled httpx client. Admin-supplied guardrail code can
      therefore issue outbound HTTP requests; operators who need to
      constrain that can set CUSTOM_CODE_HTTP_ALLOWED_HOSTS (comma-
      separated host allowlist) — the primitives refuse unlisted hosts.
    - Execution is bounded by a 5-second deadline on both the live
      guardrail path and the /test endpoint.

    Users write an `apply_guardrail(inputs, request_data, input_type)` function
    that returns one of:
    - allow() - let the request/response through
    - block(reason) - reject with a message
    - modify(texts=...) - transform the content

    Example:
        def apply_guardrail(inputs, request_data, input_type):
            for text in inputs["texts"]:
                if regex_match(text, r"password"):
                    return block("Sensitive content detected")
            return allow()
    """

    def __init__(
        self,
        custom_code: str,
        guardrail_name: Optional[str] = "custom_code",
        **kwargs: Any,
    ) -> None:
        """
        Initialize the custom code guardrail.

        Args:
            custom_code: The source code containing apply_guardrail function
            guardrail_name: Name of this guardrail instance
            **kwargs: Additional arguments passed to CustomGuardrail
        """
        self.custom_code = custom_code
        self._compiled_function: Optional[Any] = None
        self._compile_lock = threading.Lock()
        self._compile_error: Optional[str] = None

        supported_event_hooks = [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
            GuardrailEventHooks.logging_only,
        ]

        super().__init__(
            guardrail_name=guardrail_name,
            supported_event_hooks=supported_event_hooks,
            **kwargs,
        )

        # Compile the code on initialization
        self._compile_custom_code()

    @staticmethod
    def get_config_model() -> Optional[Type[GuardrailConfigModel]]:
        """Returns the config model for the UI."""
        return CustomCodeGuardrailConfigModel

    def _do_compile(self) -> None:
        """Internal compilation method without lock. Expected to run inside _compile_lock."""
        exec_globals = build_sandbox_globals()
        compiled = compile_sandboxed(self.custom_code)
        exec(compiled, exec_globals)  # noqa: S102

        if "apply_guardrail" not in exec_globals:
            raise CustomCodeCompilationError(
                "Custom code must define an 'apply_guardrail' function. "
                "Expected signature: apply_guardrail(inputs, request_data, input_type)"
            )

        apply_fn = exec_globals["apply_guardrail"]
        if not callable(apply_fn):
            raise CustomCodeCompilationError("'apply_guardrail' must be a callable function")

        self._compiled_function = apply_fn

    def _compile_custom_code(self) -> None:
        """
        Compile the custom code and extract the apply_guardrail function.

        The code runs in a sandboxed environment with only the allowed primitives.
        """
        with self._compile_lock:
            if self._compiled_function is not None:
                return

            try:
                self._do_compile()
                verbose_proxy_logger.debug(f"Custom code guardrail '{self.guardrail_name}' compiled successfully")

            except SyntaxError as e:
                self._compile_error = f"Syntax error in custom code: {e}"
                raise CustomCodeCompilationError(self._compile_error) from e
            except CustomCodeCompilationError:
                raise
            except Exception as e:
                self._compile_error = f"Failed to compile custom code: {e}"
                raise CustomCodeCompilationError(self._compile_error) from e

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        """
        Apply the custom code guardrail to the inputs.

        This method calls the user-defined apply_guardrail function and
        processes its result to determine the appropriate action.

        The user-defined function can be either sync or async:
        - Sync: def apply_guardrail(inputs, request_data, input_type): ...
        - Async: async def apply_guardrail(inputs, request_data, input_type): ...

        Async functions are recommended when using http_request, http_get, or
        http_post primitives to avoid blocking the event loop.

        Args:
            inputs: Dictionary containing texts, images, tool_calls
            request_data: The original request data with metadata
            input_type: "request" for pre-call, "response" for post-call
            logging_obj: Optional logging object

        Returns:
            GenericGuardrailAPIInputs - possibly modified

        Raises:
            HTTPException: If content is blocked
            CustomCodeExecutionError: If execution fails
        """
        if self._compiled_function is None:
            if self._compile_error:
                raise CustomCodeExecutionError(f"Custom code guardrail not compiled: {self._compile_error}")
            raise CustomCodeExecutionError("Custom code guardrail not compiled")

        try:
            # Prepare inputs dict for the function

            # Prepare request_data with safe subset of information
            safe_request_data = self._prepare_safe_request_data(request_data)

            # Execute the custom function - handle both sync and async functions,
            # bounded by the same deadline the /test endpoint enforces so a
            # pathological guardrail cannot pin a live worker. Async functions
            # that block forever inside a primitive's HTTP call are cancelled
            # by wait_for; sync CPU-bound loops inside an async function are
            # not interruptible in Python, but every awaited primitive
            # (http_request et al.) carries its own httpx timeout too.
            result = self._compiled_function(inputs, safe_request_data, input_type)

            # If the function is async (returns a coroutine), await it
            if asyncio.iscoroutine(result):
                result = await asyncio.wait_for(result, timeout=_EXECUTION_TIMEOUT_SECONDS)

            # Process the result
            return self._process_result(
                result=result,
                inputs=inputs,
                request_data=request_data,
                input_type=input_type,
            )

        except asyncio.TimeoutError as e:
            verbose_proxy_logger.error(
                f"Custom code guardrail '{self.guardrail_name}' exceeded {_EXECUTION_TIMEOUT_SECONDS}s execution timeout"
            )
            raise CustomCodeExecutionTimeoutError(
                f"Custom code guardrail execution exceeded {_EXECUTION_TIMEOUT_SECONDS} seconds",
                details={
                    "guardrail_name": self.guardrail_name,
                    "input_type": input_type,
                },
            ) from e
        except HTTPException:
            # Re-raise HTTP exceptions (from block action)
            raise
        except ModifyResponseException:
            # Pre-call block uses passthrough; must not wrap as execution error (500)
            raise
        except CustomCodeExecutionTimeoutError:
            raise
        except Exception as e:
            verbose_proxy_logger.error(f"Custom code guardrail '{self.guardrail_name}' execution error: {e}")
            raise CustomCodeExecutionError(
                f"Custom code guardrail execution failed: {e}",
                details={
                    "guardrail_name": self.guardrail_name,
                    "input_type": input_type,
                },
            ) from e

    def _prepare_safe_request_data(self, request_data: dict) -> Dict[str, Any]:
        """
        Prepare a safe subset of request_data for code execution.

        This filters out sensitive information and provides only what's
        needed for guardrail logic.

        Args:
            request_data: The full request data

        Returns:
            Safe subset of request data
        """
        metadata = request_data.get("metadata", {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        plain_metadata = _filter_plain_metadata(metadata)
        plain_model = _plain_scalar(request_data.get("model"))
        return {
            "model": None if plain_model is _NON_PLAIN else plain_model,
            "user_id": plain_metadata.get("user_api_key_user_id"),
            "team_id": plain_metadata.get("user_api_key_team_id"),
            "end_user_id": plain_metadata.get("user_api_key_end_user_id"),
            "metadata": plain_metadata,
        }

    def _process_result(
        self,
        result: Any,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
    ) -> GenericGuardrailAPIInputs:
        """
        Process the result from the custom code function.

        Args:
            result: The return value from apply_guardrail
            inputs: The original inputs
            request_data: The request data
            input_type: "request" or "response"

        Returns:
            GenericGuardrailAPIInputs - possibly modified

        Raises:
            HTTPException: If action is "block"
        """
        if not isinstance(result, dict):
            verbose_proxy_logger.warning(
                f"Custom code guardrail '{self.guardrail_name}': "
                f"Expected dict result, got {type(result).__name__}. Treating as allow."
            )
            return inputs

        action = result.get("action", "allow")

        if action == "allow":
            verbose_proxy_logger.debug(f"Custom code guardrail '{self.guardrail_name}': Allowing {input_type}")
            return inputs

        elif action == "block":
            reason = result.get("reason", "Blocked by custom code guardrail")
            detection_info = result.get("detection_info", {})

            verbose_proxy_logger.info(
                f"Custom code guardrail '{self.guardrail_name}': Blocking {input_type} - {reason}"
            )

            is_output = input_type == "response"

            # For pre-call, raise passthrough exception to return synthetic response
            if not is_output:
                self.raise_passthrough_exception(
                    violation_message=reason,
                    request_data=request_data,
                    detection_info=detection_info,
                )

            # For post-call, raise HTTP exception
            raise HTTPException(
                status_code=400,
                detail={
                    "error": reason,
                    "guardrail": self.guardrail_name,
                    "detection_info": detection_info,
                },
            )

        elif action == "modify":
            verbose_proxy_logger.debug(f"Custom code guardrail '{self.guardrail_name}': Modifying {input_type}")

            # Apply modifications
            modified_inputs = dict(inputs)

            if "texts" in result and result["texts"] is not None:
                modified_inputs["texts"] = result["texts"]

            if "images" in result and result["images"] is not None:
                modified_inputs["images"] = result["images"]

            if "tool_calls" in result and result["tool_calls"] is not None:
                modified_inputs["tool_calls"] = result["tool_calls"]

            return cast(GenericGuardrailAPIInputs, modified_inputs)

        else:
            verbose_proxy_logger.warning(
                f"Custom code guardrail '{self.guardrail_name}': Unknown action '{action}'. Treating as allow."
            )
            return inputs

    def update_custom_code(self, new_code: str) -> None:
        """
        Update the custom code and recompile.

        This method allows hot-reloading of guardrail logic without
        restarting the server.

        Args:
            new_code: The new source code

        Raises:
            CustomCodeCompilationError: If the new code fails to compile
        """
        with self._compile_lock:
            # Reset state
            old_function = self._compiled_function
            old_code = self.custom_code
            self._compiled_function = None
            self._compile_error = None

            try:
                self.custom_code = new_code
                self._do_compile()
                verbose_proxy_logger.info(f"Custom code guardrail '{self.guardrail_name}': Code updated successfully")
            except SyntaxError as e:
                # Rollback on failure
                self.custom_code = old_code
                self._compiled_function = old_function
                self._compile_error = f"Syntax error in custom code: {e}"
                raise CustomCodeCompilationError(self._compile_error) from e
            except CustomCodeCompilationError:
                # Rollback on failure
                self.custom_code = old_code
                self._compiled_function = old_function
                raise
            except Exception as e:
                # Rollback on failure
                self.custom_code = old_code
                self._compiled_function = old_function
                self._compile_error = f"Failed to compile custom code: {e}"
                raise CustomCodeCompilationError(self._compile_error) from e
