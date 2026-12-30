import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fastapi import status

from litellm.proxy._types import ProxyErrorTypes, ProxyException
from litellm.router_utils.thinking_effort import (
    DEFAULT_FIELD,
    OPTIONS_FIELD,
    EffortPolicy,
    group_key,
    policy_error,
    policy_from_model_info,
    requires_effort_options,
)


@dataclass(frozen=True, slots=True)
class GroupMember:
    model_id: str
    key: tuple[str | None, str]
    model_info: Mapping[str, object]
    in_db: bool

    @property
    def policy(self) -> EffortPolicy | None:
        return policy_from_model_info(self.model_info)


def _rejected(message: str) -> ProxyException:
    return ProxyException(
        message=message,
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_400_BAD_REQUEST,
        param=OPTIONS_FIELD,
    )


def parse_model_info(raw: object) -> dict[str, object]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def db_member(model_id: str, model_name: str, raw_model_info: object) -> GroupMember:
    model_info = parse_model_info(raw_model_info)
    return GroupMember(model_id=model_id, key=group_key(model_name, model_info), model_info=model_info, in_db=True)


def config_members(model_list: Sequence[Mapping[str, object]]) -> tuple[GroupMember, ...]:
    return tuple(
        GroupMember(
            model_id=str(info.get("id")),
            key=group_key(str(model.get("model_name")), info),
            model_info=info,
            in_db=False,
        )
        for model in model_list
        for info in (model.get("model_info"),)
        if isinstance(info, Mapping) and not info.get("db_model")
    )


def _describe(policy: EffortPolicy | None) -> str:
    if policy is None:
        return "not set"
    return f"{OPTIONS_FIELD}={list(policy.options)}, {DEFAULT_FIELD}={policy.default}"


def _same_policy(left: EffortPolicy | None, right: EffortPolicy | None) -> bool:
    if left is None or right is None:
        return left is right
    return left.matches(right)


def _require_valid(policy: EffortPolicy | None) -> None:
    error = policy_error(policy) if policy is not None else None
    if error is not None:
        raise _rejected(error)


def _require_same_as_group(name: str, policy: EffortPolicy | None, siblings: Sequence[GroupMember]) -> None:
    mismatch = next((member for member in siblings if not _same_policy(member.policy, policy)), None)
    if mismatch is None:
        return
    if mismatch.policy is None:
        raise _rejected(
            f"Model '{name}' already exists without {OPTIONS_FIELD}. "
            "Set them on the existing model first; this updates all its servers. Then retry."
        )
    raise _rejected(
        f"All servers named '{name}' must have the same thinking effort options. "
        f"Existing: {_describe(mismatch.policy)}. Received: {_describe(policy)}."
    )


def _options_required() -> ProxyException:
    return _rejected(
        f"model_info.{OPTIONS_FIELD} is required for self-hosted chat models, "
        f'e.g. ["none", "high", "max"] with {DEFAULT_FIELD}="high". '
        "Use [] for a non-thinking model. For embedding, rerank or audio models set model_info.mode."
    )


def check_edit_keeps_required_options(
    current_params: Mapping[str, object],
    current_info: Mapping[str, object],
    new_params: Mapping[str, object],
    new_info: Mapping[str, object],
) -> None:
    if not requires_effort_options(new_params, new_info):
        return
    already_unset = policy_from_model_info(current_info) is None
    if already_unset and requires_effort_options(current_params, current_info):
        return
    raise _options_required()


def check_new_model(
    model_name: str,
    litellm_params: Mapping[str, object],
    model_info: Mapping[str, object],
    members: Sequence[GroupMember],
) -> None:
    policy = policy_from_model_info(model_info)
    if policy is None and requires_effort_options(litellm_params, model_info):
        raise _options_required()
    _require_valid(policy)
    key = group_key(model_name, model_info)
    _require_same_as_group(model_name, policy, tuple(member for member in members if member.key == key))


def siblings_to_update(
    current: GroupMember,
    new_key: tuple[str | None, str],
    new_policy: EffortPolicy | None,
    members: Sequence[GroupMember],
) -> tuple[GroupMember, ...]:
    """Validate an edit and return the other DB servers of the same name that must get the new policy."""
    policy_changed = not _same_policy(current.policy, new_policy)
    renamed = new_key != current.key
    if not policy_changed and not renamed:
        return ()
    _require_valid(new_policy)
    siblings = tuple(member for member in members if member.key == new_key and member.model_id != current.model_id)
    if renamed:
        _require_same_as_group(new_key[1], new_policy, siblings)
        return ()
    config_mismatch = tuple(m for m in siblings if not m.in_db and not _same_policy(m.policy, new_policy))
    if config_mismatch:
        raise _rejected(
            f"Model '{new_key[1]}' also has servers in config.yaml with {_describe(config_mismatch[0].policy)}. "
            "Change config.yaml to the new options first."
        )
    return tuple(m for m in siblings if m.in_db and not _same_policy(m.policy, new_policy))


def with_policy(model_info: Mapping[str, object], policy: EffortPolicy | None) -> dict[str, object]:
    rest = {key: value for key, value in model_info.items() if key not in (OPTIONS_FIELD, DEFAULT_FIELD)}
    if policy is None:
        return rest
    return {
        **rest,
        OPTIONS_FIELD: list(policy.options),
        **({DEFAULT_FIELD: policy.default} if policy.default is not None else {}),
    }


def merged_policy(
    current: Mapping[str, object], patch: Mapping[str, object], patched_fields: frozenset[str]
) -> EffortPolicy | None:
    if OPTIONS_FIELD in patched_fields and patch.get(OPTIONS_FIELD) is None:
        return None
    return policy_from_model_info(
        {
            field: patch.get(field) if patch.get(field) is not None else current.get(field)
            for field in (OPTIONS_FIELD, DEFAULT_FIELD)
        }
    )
