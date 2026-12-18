from datetime import datetime, timezone
from types import SimpleNamespace
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints import bench_run_endpoints
from litellm.proxy.management_endpoints.bench_run_endpoints import (
    BenchRunResponse,
    DeleteBenchRunRequest,
    NewBenchRunRequest,
    delete_bench_run,
    list_bench_runs,
    new_bench_run,
)


_NOW: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _stored_row(**overrides: object) -> SimpleNamespace:
    fields: Final[dict[str, object]] = {
        "bench_run_id": "run-1",
        "model_name": "vllm/llama",
        "deployment_server": "vllm",
        "bench_type": "random",
        "input_tokens": 512,
        "output_tokens": 128,
        "max_concurrency": 8,
        "max_num_batched_tokens": 8192,
        "tensor_parallel_size": 2,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "kv_cache_dtype": "fp8",
        "speculative_draft_model": None,
        "num_speculative_tokens": None,
        "raw_command": "vllm bench serve --model llama",
        "raw_results": "Serving Benchmark Result",
        "created_at": _NOW,
        "created_by": "operator@example.com",
        "updated_at": _NOW,
        "updated_by": "operator@example.com",
        **overrides,
    }
    dumped: Final = lambda: dict(fields)
    return SimpleNamespace(**fields, model_dump=dumped)


def _admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test", user_role=LitellmUserRoles.PROXY_ADMIN.value)


def _non_admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test", user_role=LitellmUserRoles.INTERNAL_USER.value)


def _install(monkeypatch: pytest.MonkeyPatch, table: SimpleNamespace) -> None:
    client: Final = SimpleNamespace(writer_db=SimpleNamespace(litellm_benchrun=table))
    monkeypatch.setattr(bench_run_endpoints, "_repository", lambda: bench_run_endpoints.BenchRunRepository(client, use_writer=True))


class _Request:
    pass


async def test_a_recorded_run_reaches_the_table_with_every_server_field_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create: Final = AsyncMock(return_value=_stored_row())
    _install(monkeypatch, SimpleNamespace(create=create))

    await new_bench_run(
        _Request(),
        NewBenchRunRequest(
            model_name="  vllm/llama  ",
            deployment_server="vllm",
            max_num_batched_tokens=8192,
            tensor_parallel_size=2,
            kv_cache_dtype="fp8",
            created_by="operator@example.com",
        ),
        user_api_key_dict=_admin(),
    )

    written: Final = create.await_args.kwargs["data"]
    assert written["model_name"] == "vllm/llama"
    assert written["max_num_batched_tokens"] == 8192
    assert written["tensor_parallel_size"] == 2
    assert written["kv_cache_dtype"] == "fp8"


async def test_a_run_is_attributed_to_whoever_recorded_it_on_both_stamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create: Final = AsyncMock(
        return_value=_stored_row(created_by="operator@example.com", updated_by="operator@example.com")
    )
    _install(monkeypatch, SimpleNamespace(create=create))

    await new_bench_run(
        _Request(),
        NewBenchRunRequest(model_name="vllm/llama", created_by="operator@example.com"),
        user_api_key_dict=_admin(),
    )

    written: Final = create.await_args.kwargs["data"]
    assert written["created_by"] == "operator@example.com"
    assert written["updated_by"] == "operator@example.com"


async def test_fields_the_caller_omitted_are_not_written_as_nulls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create: Final = AsyncMock(return_value=_stored_row())
    _install(monkeypatch, SimpleNamespace(create=create))

    await new_bench_run(
        _Request(),
        NewBenchRunRequest(model_name="vllm/llama"),
        user_api_key_dict=_admin(),
    )

    written: Final = create.await_args.kwargs["data"]
    assert "tensor_parallel_size" not in written
    assert "kv_cache_dtype" not in written


async def test_a_run_without_a_model_name_is_refused_rather_than_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create: Final = AsyncMock()
    _install(monkeypatch, SimpleNamespace(create=create))

    with pytest.raises(HTTPException) as raised:
        await new_bench_run(
            _Request(),
            NewBenchRunRequest(model_name="   "),
            user_api_key_dict=_admin(),
        )

    assert raised.value.status_code == 400
    create.assert_not_awaited()


async def test_a_non_admin_cannot_record_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    create: Final = AsyncMock()
    _install(monkeypatch, SimpleNamespace(create=create))

    with pytest.raises(HTTPException) as raised:
        await new_bench_run(
            _Request(),
            NewBenchRunRequest(model_name="vllm/llama"),
            user_api_key_dict=_non_admin(),
        )

    assert raised.value.status_code == 403
    create.assert_not_awaited()


async def test_a_non_admin_cannot_read_the_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    find_many: Final = AsyncMock(return_value=[_stored_row()])
    _install(monkeypatch, SimpleNamespace(find_many=find_many))

    with pytest.raises(HTTPException) as raised:
        await list_bench_runs(_Request(), user_api_key_dict=_non_admin())

    assert raised.value.status_code == 403
    find_many.assert_not_awaited()


async def test_the_registry_reads_newest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    find_many: Final = AsyncMock(return_value=[_stored_row()])
    _install(monkeypatch, SimpleNamespace(find_many=find_many))

    await list_bench_runs(_Request(), user_api_key_dict=_admin())

    assert find_many.await_args.kwargs["order"] == {"created_at": "desc"}


async def test_a_listed_run_carries_the_server_config_it_was_stored_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    find_many: Final = AsyncMock(return_value=[_stored_row()])
    _install(monkeypatch, SimpleNamespace(find_many=find_many))

    listed: Final = await list_bench_runs(_Request(), user_api_key_dict=_admin())

    assert isinstance(listed[0], BenchRunResponse)
    assert listed[0].max_num_batched_tokens == 8192
    assert listed[0].tensor_parallel_size == 2
    assert listed[0].speculative_draft_model is None


async def test_deleting_a_run_that_is_not_there_reports_it_missing_rather_than_succeeding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delete: Final = AsyncMock(return_value=None)
    _install(monkeypatch, SimpleNamespace(delete=delete))

    with pytest.raises(HTTPException) as raised:
        await delete_bench_run(
            _Request(),
            DeleteBenchRunRequest(bench_run_id="run-1"),
            user_api_key_dict=_admin(),
        )

    assert raised.value.status_code == 404


async def test_deleting_a_stored_run_removes_it_by_id(monkeypatch: pytest.MonkeyPatch) -> None:
    delete: Final = AsyncMock(return_value=_stored_row())
    _install(monkeypatch, SimpleNamespace(delete=delete))

    removed: Final = await delete_bench_run(
        _Request(),
        DeleteBenchRunRequest(bench_run_id="run-1"),
        user_api_key_dict=_admin(),
    )

    assert delete.await_args.kwargs["where"] == {"bench_run_id": "run-1"}
    assert removed == {"success": True}
    assert isinstance(removed, MappingProxyType)
