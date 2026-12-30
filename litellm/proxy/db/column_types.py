from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cache
from types import MappingProxyType, NoneType, UnionType
from typing import Union, get_args, get_origin

from pydantic import BaseModel

from litellm._logging import verbose_proxy_logger

_EPOCH_UTC: datetime = datetime(1970, 1, 1, tzinfo=timezone.utc)
_EMPTY_BY_TYPE: Mapping[object, object] = MappingProxyType(
    {
        str: "",
        int: 0,
        float: 0.0,
        bool: False,
        datetime: _EPOCH_UTC,
    }
)
_STRING_OR_BYTES: tuple[type, ...] = (str, bytes, bytearray)
_CONTAINER_TYPES: tuple[type, ...] = (Mapping, Sequence, AbstractSet)


@dataclass(frozen=True, slots=True)
class ScalarColumn:
    empty: object
    optional: bool


def _scalar_column(annotation: object) -> ScalarColumn | None:
    members = get_args(annotation) if get_origin(annotation) in (Union, UnionType) else (annotation,)
    non_null = tuple(member for member in members if member is not NoneType)
    if len(non_null) != 1 or non_null[0] not in _EMPTY_BY_TYPE:
        return None
    return ScalarColumn(empty=_EMPTY_BY_TYPE[non_null[0]], optional=len(non_null) != len(members))


def scalar_columns_from_model(model: type[BaseModel]) -> Mapping[str, ScalarColumn]:
    return MappingProxyType(
        {
            name: column
            for name, field in model.model_fields.items()
            if (column := _scalar_column(field.annotation)) is not None
        }
    )


def _import_spend_log_model() -> type[BaseModel]:
    try:
        from prisma.models import LiteLLM_SpendLogs
    except ImportError as e:
        raise RuntimeError(
            "Spend log column types are derived from the generated Prisma client, which could not be imported. "
            "Run `prisma generate` against litellm/proxy/schema.prisma."
        ) from e
    return LiteLLM_SpendLogs


def load_spend_log_scalar_columns(
    load_model: Callable[[], type[BaseModel]] = _import_spend_log_model,
) -> Mapping[str, ScalarColumn]:
    return scalar_columns_from_model(load_model())


@cache
def spend_log_scalar_columns() -> Mapping[str, ScalarColumn]:
    return load_spend_log_scalar_columns()


def _is_container(value: object) -> bool:
    return not isinstance(value, _STRING_OR_BYTES) and isinstance(value, _CONTAINER_TYPES)


def conform_spend_log_columns(row: Mapping[str, object]) -> Mapping[str, object]:
    replacements = {
        name: None if column.optional else column.empty
        for name, column in spend_log_scalar_columns().items()
        if _is_container(row.get(name))
    }
    if not replacements:
        return row
    conformed = {**row, **replacements}
    for name in replacements:
        verbose_proxy_logger.error(
            "Spend log request_id=%s: column %s held a container value and was replaced with the column's "
            "empty value; the request should have been rejected at the proxy boundary",
            conformed.get("request_id"),
            name,
        )
    return conformed
