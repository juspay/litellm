"""An in-memory database holding the three tables the service-account flow reads and writes: service accounts,
users and keys. It answers the Prisma query shapes that flow sends (equality, `in`, `not`, `has`, `set`) and keeps
every row as an object with attribute access, as prisma-client-py returns them."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType, SimpleNamespace
from typing import Final

from pydantic import TypeAdapter


class Row(SimpleNamespace):
    def model_dump(self) -> Mapping[str, object]:
        return dict(vars(self))

    def dict(self) -> Mapping[str, object]:
        return dict(vars(self))


_CONDITION: Final = TypeAdapter(Mapping[str, object])
_LISTED: Final = TypeAdapter(tuple[object, ...])
_MOMENT: Final = TypeAdapter(datetime)


def _holds(value: object, condition: object) -> bool:
    if not isinstance(condition, Mapping):
        return value == condition
    operators: Final = _CONDITION.validate_python(condition)
    if "in" in operators:
        return value in _LISTED.validate_python(operators["in"])
    if "not" in operators:
        return value != operators["not"]
    if "has" in operators:
        return operators["has"] in _LISTED.validate_python(value)
    if "gte" in operators or "lte" in operators:
        return _within(value, operators.get("gte"), operators.get("lte"))
    return value == condition


def _within(value: object, earliest: object, latest: object) -> bool:
    moment: Final = _MOMENT.validate_python(value)
    return (earliest is None or moment >= _MOMENT.validate_python(earliest)) and (
        latest is None or moment <= _MOMENT.validate_python(latest)
    )


def _matches(row: Row, where: Mapping[str, object] | None) -> bool:
    return all(_holds(getattr(row, name, None), condition) for name, condition in (where or {}).items())


def _written(data: Mapping[str, object]) -> Mapping[str, object]:
    """Prisma's `{"set": [...]}` list update writes the list itself."""
    return {name: _set_value(value) for name, value in data.items()}


def _set_value(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    operation: Final = _CONDITION.validate_python(value)
    return operation["set"] if "set" in operation else operation


@dataclass
class Table:
    key: str
    defaults: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))
    rows: list[Row] = field(default_factory=list)  # mutable-ok: the fake database is the state under test

    def add(self, **values: object) -> Row:  # kwargs-ok: a row of the test double takes any column of its table
        row: Final = Row(**{**self.defaults, **values})
        self.rows.append(row)
        return row

    def get(self, key_value: str) -> Row | None:
        return next((row for row in self.rows if getattr(row, self.key) == key_value), None)

    async def find_unique(self, where: Mapping[str, object], include: object = None) -> Row | None:
        return next((row for row in self.rows if _matches(row, where)), None)

    async def find_first(self, where: Mapping[str, object] | None = None, include: object = None) -> Row | None:
        return next((row for row in self.rows if _matches(row, where)), None)

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        include: object = None,
        take: int | None = None,
        skip: int | None = None,
        order: Mapping[str, str] | None = None,
    ) -> Sequence[Row]:
        matched: Final = [row for row in self.rows if _matches(row, where)]
        ordered: Final = (
            matched
            if not order
            else sorted(
                matched,
                key=lambda row: getattr(row, next(iter(order))),
                reverse=next(iter(order.values())) == "desc",
            )
        )
        start: Final = skip or 0
        return ordered[start : None if take is None else start + take]

    async def count(self, where: Mapping[str, object] | None = None) -> int:
        return len(await self.find_many(where))

    async def create(self, data: Mapping[str, object], include: object = None) -> Row:
        return self.add(**_written(data))

    async def update(self, where: Mapping[str, object], data: Mapping[str, object], include: object = None) -> Row:
        row: Final = await self.find_unique(where)
        if row is None:
            raise LookupError(f"no row matches {where}")
        vars(row).update(_written(data))
        return row

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        matched: Final = await self.find_many(where)
        for row in matched:
            vars(row).update(_written(data))
        return len(matched)

    async def upsert(
        self, where: Mapping[str, object], data: Mapping[str, Mapping[str, object]], include: object = None
    ) -> Row:
        existing: Final = await self.find_unique(where)
        if existing is None:
            return await self.create(data["create"])
        return await self.update(where, data["update"])

    async def delete(self, where: Mapping[str, object], include: object = None) -> Row:
        row: Final = await self.find_unique(where)
        if row is None:
            raise LookupError(f"no row matches {where}")
        self.rows.remove(row)
        return row

    async def delete_many(self, where: Mapping[str, object] | None = None) -> int:
        matched: Final = await self.find_many(where)
        for row in matched:
            self.rows.remove(row)
        return len(matched)


@dataclass
class ServiceAccountDb:
    litellm_serviceaccounttable: Table = field(
        default_factory=lambda: Table(
            key="user_id",
            defaults={
                "owner_ids": [],
                "name": None,
                "requested_models": [],
                "use_case": None,
                "requested_rpm_limit": None,
                "requested_parallel_requests_limit": None,
                "is_active": False,
                "is_key_rotation_requested": False,
                "public_key": None,
                "requester": None,
                "created_at": None,
            },
        )
    )
    litellm_usertable: Table = field(
        default_factory=lambda: Table(
            key="user_id", defaults={"user_email": None, "team_id": None, "teams": [], "models": []}
        )
    )
    litellm_verificationtoken: Table = field(
        default_factory=lambda: Table(
            key="token",
            defaults={
                "user_id": None,
                "team_id": None,
                "key_alias": None,
                "key_name": None,
                "expires": None,
                "blocked": None,
                "spend": 0.0,
                "created_at": None,
            },
        )
    )


@dataclass
class FakePrismaClient:
    db: ServiceAccountDb = field(default_factory=ServiceAccountDb)

    @property
    def writer_db(self) -> ServiceAccountDb:
        return self.db

    @property
    def accounts(self) -> Table:
        return self.db.litellm_serviceaccounttable

    @property
    def users(self) -> Table:
        return self.db.litellm_usertable

    @property
    def keys(self) -> Table:
        return self.db.litellm_verificationtoken
