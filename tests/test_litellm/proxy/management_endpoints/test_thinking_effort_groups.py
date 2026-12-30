import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.management_endpoints.model_management_endpoints import add_new_model, patch_model, update_db_model
from litellm.proxy.management_helpers.thinking_effort_groups import check_new_model, config_members, db_member
from litellm.types.router import Deployment, ModelInfo, updateDeployment, updateLiteLLMParams

VLLM = {"model": "hosted_vllm/glm", "api_base": "http://gpu/v1"}


@pytest.fixture(autouse=True)
def _salt_key(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-test-salt")


ADMIN = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")


def _info(options=None, default=None, **extra):
    effort = {} if options is None else {"thinking_effort_options": options}
    return {**effort, **({} if default is None else {"default_thinking_effort": default}), **extra}


GLM = _info(["none", "high", "max"], "high")


def _row(model_id, name, info, params=VLLM):
    data = {
        "model_id": model_id,
        "model_name": name,
        "litellm_params": dict(params),
        "model_info": {"id": model_id, **info},
    }
    row = MagicMock(**data)
    row.model_name = name
    row.model_dump = MagicMock(return_value=data)
    row.model_dump_json = MagicMock(return_value=json.dumps(data))
    return row


class _Table:
    def __init__(self, rows):
        self.rows = {row.model_id: row for row in rows}
        self.updates = {}
        self.create = AsyncMock(return_value=_row("new", "glm", GLM))

    async def find_unique(self, where):
        return self.rows.get(where["model_id"])

    async def find_many(self, where):
        name = where["model_name"]
        if isinstance(name, dict):
            return [r for r in self.rows.values() if r.model_name.startswith(name["startswith"])]
        return [r for r in self.rows.values() if r.model_name == name]

    async def update(self, where, data):
        self.updates[where["model_id"]] = data
        return self.rows[where["model_id"]]


class _Prisma:
    def __init__(self, *rows):
        self.table = _Table(rows)
        self.tx_table = _Table(rows)
        tx_table = self.tx_table

        class _Tx:
            async def __aenter__(self):
                return SimpleNamespace(litellm_proxymodeltable=tx_table)

            async def __aexit__(self, *exc):
                return False

        self.db = SimpleNamespace(litellm_proxymodeltable=self.table, tx=_Tx)


@pytest.fixture
def proxy():
    def _start(*rows, config=()):
        prisma = _Prisma(*rows)
        values = {
            "prisma_client": prisma,
            "store_model_in_db": True,
            "premium_user": True,
            "llm_router": SimpleNamespace(model_list=list(config)),
            "proxy_config": SimpleNamespace(add_deployment=AsyncMock()),
            "general_settings": {},
        }
        for name, value in values.items():
            started = patch(f"litellm.proxy.proxy_server.{name}", value)
            started.start()
            patches.append(started)
        return prisma

    module = "litellm.proxy.management_endpoints.model_management_endpoints"
    patches = [
        patch(f"{module}.clear_cache", AsyncMock()),
        patch(f"{module}.create_object_audit_log", AsyncMock()),
        patch(f"{module}.encrypt_value_helper", lambda value, **_: value),
    ]
    for item in patches:
        item.start()
    yield _start
    for item in reversed(patches):
        item.stop()


async def _add(name, info, params=VLLM):
    return await add_new_model(Deployment(model_name=name, litellm_params=params, model_info=info), ADMIN)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "existing, new, fragment",
    [
        (None, _info(), "is required"),
        (None, _info(["high"]), "is required"),
        (None, _info(["high"], "max"), "must be one of"),
        (GLM, _info(["low", "high"], "high"), "must have the same"),
        (GLM, _info(["none", "high", "max"], "max"), "must have the same"),
        (GLM, _info([]), "must have the same"),
        (_info(), GLM, "Set them on the existing model first"),
    ],
)
async def test_add_is_rejected_and_nothing_is_created(proxy, existing, new, fragment):
    prisma = proxy(*(() if existing is None else (_row("1", "glm", existing),)))
    with pytest.raises(ProxyException) as error:
        await _add("glm", new)
    assert str(error.value.code) == "400"
    assert fragment in error.value.message
    prisma.table.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, info, params",
    [
        ("glm", _info(["max", "high", "none"], "high"), VLLM),
        ("other", _info(["low"], "low"), VLLM),
        ("other", _info([]), VLLM),
        ("bge", _info(mode="embedding"), VLLM),
        ("claude", _info(), {"model": "anthropic/claude"}),
    ],
)
async def test_add_is_accepted(proxy, name, info, params):
    prisma = proxy(_row("1", "glm", GLM))
    await _add(name, info, params)
    prisma.table.create.assert_awaited_once()


def test_config_servers_count_as_the_same_name():
    members = config_members([{"model_name": "glm", "model_info": {"id": "c", **GLM}}])
    with pytest.raises(ProxyException):
        check_new_model("glm", VLLM, _info(["low"], "low"), members)


def test_team_models_are_compared_by_team_and_public_name():
    team = {"team_id": "t1", "team_public_model_name": "glm"}
    members = (db_member("1", "model_name_t1_uuid", {**GLM, **team}),)
    different = _info(["low"], "low")
    with pytest.raises(ProxyException):
        check_new_model("glm", VLLM, {**different, "team_id": "t1"}, members)
    check_new_model("glm", VLLM, {**different, "team_id": "t2"}, members)
    check_new_model("glm", VLLM, different, members)


async def _patch(model_id, **fields):
    return await patch_model(model_id, updateDeployment(**fields), ADMIN)


@pytest.mark.asyncio
async def test_edit_updates_every_server_of_the_name_in_one_transaction(proxy):
    prisma = proxy(_row("1", "glm", GLM), _row("2", "glm", {**GLM, "sticky_weight": 2}), _row("3", "other", GLM))
    await _patch("1", model_info=ModelInfo(id="1", **_info(["low", "high"], "low")))

    assert prisma.table.updates == {}
    assert set(prisma.tx_table.updates) == {"1", "2"}
    saved = {key: json.loads(value["model_info"]) for key, value in prisma.tx_table.updates.items()}
    assert all(info["thinking_effort_options"] == ["low", "high"] for info in saved.values())
    assert all(info["default_thinking_effort"] == "low" for info in saved.values())
    assert saved["2"]["sticky_weight"] == 2
    assert "litellm_params" not in prisma.tx_table.updates["2"]


@pytest.mark.asyncio
async def test_unrelated_edit_does_not_touch_other_servers(proxy):
    prisma = proxy(_row("1", "glm", _info()), _row("2", "glm", _info()))
    await _patch("1", model_info=ModelInfo(id="1", sticky_weight=3))
    assert set(prisma.table.updates) == {"1"}
    assert prisma.tx_table.updates == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields, config, fragment",
    [
        ({"model_info": ModelInfo(id="1", thinking_effort_options=["low"])}, (), "must be one of"),
        ({"model_name": "other"}, (), "must have the same"),
        (
            {"model_info": ModelInfo(id="1", **_info(["low"], "low"))},
            ({"model_name": "glm", "model_info": {"id": "c", **GLM}},),
            "config.yaml",
        ),
    ],
)
async def test_edit_is_rejected_and_nothing_is_saved(proxy, fields, config, fragment):
    prisma = proxy(_row("1", "glm", GLM), _row("3", "other", _info(["low"], "low")), config=config)
    with pytest.raises(ProxyException) as error:
        await _patch("1", **fields)
    assert fragment in error.value.message
    assert prisma.table.updates == {} and prisma.tx_table.updates == {}


CLOUD = {"model": "openrouter/glm"}


def _encrypted(params):
    return {
        k: encrypt_value_helper(v, context=f"LiteLLM_ProxyModelTable:litellm_params.{k}") for k, v in params.items()
    }


TO_VLLM = {"litellm_params": updateLiteLLMParams(**VLLM)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, info, fields",
    [
        (CLOUD, {}, TO_VLLM),
        (VLLM, GLM, {"model_info": ModelInfo(id="1", thinking_effort_options=None)}),
        (VLLM, {"mode": "embedding"}, {"model_info": ModelInfo(id="1", mode="chat")}),
    ],
)
async def test_edit_cannot_leave_a_self_hosted_model_without_options(proxy, params, info, fields):
    prisma = proxy(_row("1", "glm", info, _encrypted(params)))
    with pytest.raises(ProxyException) as error:
        await _patch("1", **fields)
    assert "is required for self-hosted" in error.value.message
    assert prisma.table.updates == {} and prisma.tx_table.updates == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, info, fields",
    [
        (VLLM, {}, {"litellm_params": updateLiteLLMParams(api_base="http://gpu2/v1")}),
        (CLOUD, GLM, {"model_info": ModelInfo(id="1", thinking_effort_options=None)}),
        (CLOUD, {}, {**TO_VLLM, "model_info": ModelInfo(id="1", **GLM)}),
    ],
)
async def test_edit_that_does_not_drop_required_options_is_saved(proxy, params, info, fields):
    prisma = proxy(_row("1", "glm", info, _encrypted(params)))
    await _patch("1", **fields)
    assert set(prisma.table.updates) == {"1"}


@pytest.mark.parametrize(
    "patch_info, expected",
    [
        ({"thinking_effort_options": []}, {"thinking_effort_options": []}),
        ({"thinking_effort_options": None}, {}),
        ({"sticky_weight": 1}, GLM),
    ],
)
def test_saved_policy_never_keeps_a_stale_default(patch_info, expected):
    current = Deployment(model_name="glm", litellm_params=VLLM, model_info={"id": "1", **GLM})
    saved = json.loads(
        update_db_model(current, updateDeployment(model_info=ModelInfo(id="1", **patch_info)))["model_info"]
    )
    fields = ("thinking_effort_options", "default_thinking_effort")
    assert {key: saved[key] for key in fields if key in saved} == expected
