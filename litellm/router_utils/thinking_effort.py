import re
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias
from urllib.parse import urlparse

from typing_extensions import assert_never

from litellm._logging import verbose_router_logger
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_effort_from_thinking_budget

OPTIONS_FIELD = "thinking_effort_options"
DEFAULT_FIELD = "default_thinking_effort"
METADATA_KEY = "litellm_thinking_effort"
THINKING_OFF = "none"

LEGACY_EFFORTS = frozenset({"none", "low", "medium", "high", "max"})
EFFORT_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,64}")

_ALWAYS_SELF_HOSTED_PROVIDERS = frozenset({"hosted_vllm", "vllm", "openai_like", "custom_openai"})
_OFFICIAL_HOSTS: Mapping[str, tuple[str, ...]] = {
    "openai": ("api.openai.com",),
    "moonshot": ("api.moonshot.ai", "api.moonshot.cn"),
}
_CHAT_MODES = frozenset({None, "", "chat", "completion", "responses"})

Surface: TypeAlias = Literal["chat", "messages", "responses"]


@dataclass(frozen=True, slots=True)
class EffortPolicy:
    options: tuple[str, ...]
    default: str | None

    def matches(self, other: "EffortPolicy") -> bool:
        return frozenset(self.options) == frozenset(other.options) and self.default == other.default


@dataclass(frozen=True, slots=True)
class SendEffort:
    effort: str


@dataclass(frozen=True, slots=True)
class ThinkingOff:
    graded: bool


@dataclass(frozen=True, slots=True)
class RemoveEffort:
    pass


EffortDecision: TypeAlias = SendEffort | ThinkingOff | RemoveEffort


def policy_from_model_info(model_info: Mapping[str, object] | None) -> EffortPolicy | None:
    if model_info is None:
        return None
    options = model_info.get(OPTIONS_FIELD)
    if not isinstance(options, (list, tuple)):
        return None
    default = model_info.get(DEFAULT_FIELD)
    return EffortPolicy(
        options=tuple(option for option in options if isinstance(option, str)),
        default=default if isinstance(default, str) and options else None,
    )


def policy_error(policy: EffortPolicy) -> str | None:
    if not policy.options:
        return None
    invalid = tuple(option for option in policy.options if not EFFORT_NAME_PATTERN.fullmatch(option))
    if invalid:
        return f"{OPTIONS_FIELD} contains invalid values: {list(invalid)}"
    if len(frozenset(policy.options)) != len(policy.options):
        return f"{OPTIONS_FIELD} contains duplicate values: {list(policy.options)}"
    if policy.default is None:
        return f"{DEFAULT_FIELD} is required when {OPTIONS_FIELD} is not empty"
    if policy.default not in policy.options:
        return f"{DEFAULT_FIELD}='{policy.default}' must be one of {list(policy.options)}"
    return None


def resolve_effort(requested: str, policy: EffortPolicy) -> EffortDecision:
    if not policy.options:
        return RemoveEffort()
    if requested == THINKING_OFF:
        return ThinkingOff(graded=THINKING_OFF in policy.options)
    if requested in policy.options:
        return SendEffort(requested)
    if policy.default is None or policy.default not in policy.options:
        return RemoveEffort()
    if policy.default == THINKING_OFF:
        return ThinkingOff(graded=True)
    return SendEffort(policy.default)


def is_self_hosted(litellm_params: Mapping[str, object]) -> bool:
    model = litellm_params.get("model")
    prefix = model.split("/", 1)[0] if isinstance(model, str) and "/" in model else None
    provider = litellm_params.get("custom_llm_provider") or prefix
    if provider in _ALWAYS_SELF_HOSTED_PROVIDERS:
        return True
    official_hosts = _OFFICIAL_HOSTS.get(provider) if isinstance(provider, str) else None
    if official_hosts is None:
        return False
    credential_name = litellm_params.get("litellm_credential_name")
    credentials: Mapping[str, object] = (
        CredentialAccessor.get_credential_values(credential_name) if isinstance(credential_name, str) else {}
    )
    api_base = (
        litellm_params.get("api_base")
        or litellm_params.get("base_url")
        or credentials.get("api_base")
        or credentials.get("base_url")
    )
    if not isinstance(api_base, str) or not api_base:
        return False
    host = urlparse(api_base).hostname or ""
    return not any(host == official or host.endswith(f".{official}") for official in official_hosts)


def requires_effort_options(litellm_params: Mapping[str, object], model_info: Mapping[str, object]) -> bool:
    model = litellm_params.get("model")
    if isinstance(model, str) and "*" in model:
        return False
    return model_info.get("mode") in _CHAT_MODES and is_self_hosted(litellm_params)


def _nested_effort(value: object) -> str | None:
    if isinstance(value, str):
        return value or None
    if isinstance(value, Mapping):
        effort = value.get("effort")
        return effort if isinstance(effort, str) and effort else None
    return None


def _effort_from_thinking(thinking: object) -> str | None:
    if not isinstance(thinking, Mapping):
        return None
    match thinking.get("type"):
        case "enabled":
            budget = thinking.get("budget_tokens")
            return reasoning_effort_from_thinking_budget(budget if isinstance(budget, int) else 0)
        case "adaptive":
            return "medium"
        case _:
            return None


def requested_effort(kwargs: Mapping[str, object], surface: Surface) -> str | None:
    thinking = kwargs.get("thinking")
    if isinstance(thinking, Mapping) and thinking.get("type") == "disabled":
        return THINKING_OFF
    top_level = _nested_effort(kwargs.get("reasoning_effort"))
    match surface:
        case "chat":
            return top_level or _effort_from_thinking(thinking)
        case "messages":
            return _nested_effort(kwargs.get("output_config")) or _effort_from_thinking(thinking) or top_level
        case "responses":
            return _nested_effort(kwargs.get("reasoning")) or top_level
        case _:
            assert_never(surface)


def generic_call_surface(original_function: object, kwargs: Mapping[str, object]) -> Surface | None:
    match getattr(original_function, "__name__", None):
        case "aresponses":
            return "responses"
        case "anthropic_messages":
            return "messages"
        case _:
            return "chat" if "messages" in kwargs else None


def _set_or_drop(kwargs: MutableMapping[str, object], key: str, value: object | None) -> None:
    if value is None:
        kwargs.pop(key, None)
    else:
        kwargs[key] = value


def _with_effort(current: object, effort: str | None) -> object | None:
    if not isinstance(current, Mapping):
        return effort
    rest = {key: value for key, value in current.items() if key != "effort"}
    if effort is not None:
        return {**rest, "effort": effort}
    return rest or None


def _graded_effort(decision: EffortDecision) -> str | None:
    match decision:
        case SendEffort(effort=effort):
            return effort
        case ThinkingOff(graded=graded):
            return THINKING_OFF if graded else None
        case RemoveEffort():
            return None
        case _:
            assert_never(decision)


def _template_flags(decision: EffortDecision) -> dict[str, object]:
    if isinstance(decision, RemoveEffort):
        return {}
    enabled = isinstance(decision, SendEffort)
    graded = _graded_effort(decision)
    return {
        "enable_thinking": enabled,
        "thinking": enabled,
        **({"reasoning_effort": graded} if graded is not None else {}),
    }


def _merge_template_flags(current: object, decision: EffortDecision) -> dict[str, object] | None:
    client_flags = dict(current) if isinstance(current, Mapping) else {}
    return {**_template_flags(decision), **client_flags} or None


def _write_native_messages(kwargs: MutableMapping[str, object], decision: EffortDecision) -> None:
    kwargs.pop("reasoning_effort", None)
    output_config = kwargs.get("output_config")
    base = output_config if isinstance(output_config, Mapping) else {}
    match decision:
        case SendEffort(effort=effort):
            kwargs["output_config"] = {**base, "effort": effort}
            thinking = kwargs.get("thinking")
            if not isinstance(thinking, Mapping) or thinking.get("type") != "enabled":
                kwargs["thinking"] = {"type": "adaptive"}
        case ThinkingOff():
            _set_or_drop(kwargs, "output_config", _with_effort(base, None))
            kwargs["thinking"] = {"type": "disabled"}
        case RemoveEffort():
            _set_or_drop(kwargs, "output_config", _with_effort(base, None))
            kwargs.pop("thinking", None)
        case _:
            assert_never(decision)


def _write_self_hosted(kwargs: MutableMapping[str, object], decision: EffortDecision, surface: Surface) -> None:
    graded = _graded_effort(decision)
    match surface:
        case "chat":
            _set_or_drop(kwargs, "reasoning_effort", _with_effort(kwargs.get("reasoning_effort"), graded))
            kwargs.pop("thinking", None)
        case "messages":
            _set_or_drop(kwargs, "reasoning_effort", graded)
            _set_or_drop(kwargs, "output_config", _with_effort(kwargs.get("output_config") or {}, None))
            kwargs.pop("thinking", None)
        case "responses":
            kwargs.pop("reasoning_effort", None)
            _set_or_drop(kwargs, "reasoning", _with_effort(kwargs.get("reasoning") or {}, graded))
            extra_body = kwargs.get("extra_body")
            body = dict(extra_body) if isinstance(extra_body, Mapping) else {}
            template = _merge_template_flags(
                kwargs.pop("chat_template_kwargs", None) or body.get("chat_template_kwargs"), decision
            )
            _set_or_drop(
                kwargs, "extra_body", {**body, **({"chat_template_kwargs": template} if template else {})} or None
            )
            return
        case _:
            assert_never(surface)
    _set_or_drop(kwargs, "chat_template_kwargs", _merge_template_flags(kwargs.get("chat_template_kwargs"), decision))


def _write_cloud(kwargs: MutableMapping[str, object], decision: EffortDecision, surface: Surface) -> None:
    graded = _graded_effort(decision)
    match surface:
        case "chat":
            _set_or_drop(kwargs, "reasoning_effort", _with_effort(kwargs.get("reasoning_effort"), graded))
            if isinstance(decision, RemoveEffort):
                kwargs.pop("thinking", None)
        case "messages":
            _write_native_messages(kwargs, decision)
        case "responses":
            kwargs.pop("reasoning_effort", None)
            _set_or_drop(kwargs, "reasoning", _with_effort(kwargs.get("reasoning") or {}, graded))
        case _:
            assert_never(surface)


def _forwards_messages_untranslated(model_info: Mapping[str, object]) -> bool:
    endpoints = model_info.get("supported_endpoints")
    return isinstance(endpoints, (list, tuple)) and "/v1/messages" in endpoints


def _cloud_model_not_told(kwargs: Mapping[str, object], decision: EffortDecision, surface: Surface) -> bool:
    if not isinstance(decision, ThinkingOff) or decision.graded:
        return False
    match surface:
        case "chat":
            return kwargs.get("thinking") is None
        case "messages":
            return False
        case "responses":
            return True
        case _:
            assert_never(surface)


def _applied_label(decision: EffortDecision) -> str:
    match decision:
        case SendEffort(effort=effort):
            return effort
        case ThinkingOff():
            return "none"
        case RemoveEffort():
            return "unsupported"
        case _:
            assert_never(decision)


def _record(kwargs: MutableMapping[str, object], metadata_key: str, requested: str | None, applied: str | None) -> None:
    metadata = kwargs.get(metadata_key)
    if not isinstance(metadata, MutableMapping):
        return
    if requested is None or applied is None:
        metadata.pop(METADATA_KEY, None)
        return
    metadata[METADATA_KEY] = {"requested": requested, "applied": applied}


def _apply_legacy(kwargs: MutableMapping[str, object]) -> str | None:
    requested = _nested_effort(kwargs.get("reasoning_effort"))
    if requested is None:
        return None
    if requested not in LEGACY_EFFORTS:
        verbose_router_logger.warning(
            "Ignoring unsupported reasoning_effort=%r; accepted values: %s", requested, sorted(LEGACY_EFFORTS)
        )
        kwargs.pop("reasoning_effort", None)
        return "unsupported"
    decision = ThinkingOff(graded=True) if requested == THINKING_OFF else SendEffort(requested)
    kwargs["chat_template_kwargs"] = _merge_template_flags(kwargs.get("chat_template_kwargs"), decision)
    return requested


def apply_thinking_effort(
    kwargs: MutableMapping[str, object],
    deployment: Mapping[str, object],
    surface: Surface,
    metadata_key: str = "metadata",
) -> None:
    """Rewrite one attempt's effort fields for the deployment the router just picked.

    Nested values are replaced, never edited: retries and fallbacks share them with the original request.
    """
    raw_model_info = deployment.get("model_info")
    model_info = raw_model_info if isinstance(raw_model_info, Mapping) else {}
    raw_params = deployment.get("litellm_params")
    litellm_params = raw_params if isinstance(raw_params, Mapping) else {}
    policy = policy_from_model_info(model_info)
    self_hosted = is_self_hosted(litellm_params)
    thinking = kwargs.get("thinking")
    keeps_budget = not self_hosted and isinstance(thinking, Mapping) and thinking.get("type") == "enabled"
    requested = requested_effort({**kwargs, "thinking": None} if keeps_budget else kwargs, surface)

    if policy is None:
        is_proxy_chat = kwargs.get("proxy_server_request") is not None and surface != "responses"
        legacy_requested = _nested_effort(kwargs.get("reasoning_effort"))
        _record(kwargs, metadata_key, legacy_requested, _apply_legacy(kwargs) if is_proxy_chat else None)
        return

    if requested is None and keeps_budget and not policy.options:
        requested = requested_effort(kwargs, surface)
    if requested is None:
        _record(kwargs, metadata_key, None, None)
        return

    decision = resolve_effort(requested, policy)
    if keeps_budget and isinstance(decision, ThinkingOff):
        kwargs.pop("thinking", None)

    if self_hosted and surface == "messages" and _forwards_messages_untranslated(model_info):
        _write_native_messages(kwargs, decision)
    elif self_hosted:
        _write_self_hosted(kwargs, decision, surface)
    else:
        _write_cloud(kwargs, decision, surface)

    not_told = not self_hosted and _cloud_model_not_told(kwargs, decision, surface)
    applied = "unsupported" if not_told else _applied_label(decision)
    _record(kwargs, metadata_key, requested, applied)
    if applied != requested:
        verbose_router_logger.info(
            "thinking effort adjusted: model=%s requested=%r applied=%s",
            deployment.get("model_name"),
            requested,
            applied,
        )


def group_key(model_name: str, model_info: Mapping[str, object]) -> tuple[str | None, str]:
    team_id = model_info.get("team_id")
    public_name = model_info.get("team_public_model_name")
    if isinstance(team_id, str) and team_id:
        return team_id, public_name if isinstance(public_name, str) and public_name else model_name
    return None, model_name


def config_policy_errors(model_list: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    entries = tuple(
        (group_key(str(model.get("model_name")), info), policy_from_model_info(info))
        for model in model_list
        for info in (model.get("model_info"),)
        if isinstance(info, Mapping)
    )
    invalid = tuple(
        f"{key[1]}: {error}"
        for key, policy in entries
        if policy is not None
        for error in (policy_error(policy),)
        if error is not None
    )
    first_policy = {key: policy for key, policy in reversed(entries)}
    mismatched = frozenset(
        key[1]
        for key, policy in entries
        for first in (first_policy[key],)
        if (policy is None) != (first is None)
        or (policy is not None and first is not None and not policy.matches(first))
    )
    return (
        *invalid,
        *(f"{name}: deployments have different {OPTIONS_FIELD}/{DEFAULT_FIELD}" for name in sorted(mismatched)),
    )
