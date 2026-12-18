"""
BENCH RUN REGISTRY

Admin-recorded benchmark results, one row per run of a model server benchmark, so the
numbers behind a deployment's capacity choice stay attached to the config that produced them.

POST /bench/run/new      - record a run
GET  /bench/run/list     - every run, newest first
POST /bench/run/delete   - delete a run by id
"""

from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Final

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ConfigDict

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_helpers.utils import management_endpoint_wrapper
from litellm.repositories.table_repositories import BenchRunRepository
from litellm.types.llms.base import LiteLLMBaseModel

router: Final = APIRouter()

_TAGS: Final[list[str | Enum]] = ["bench runs"]  # mutable-ok: FastAPI requires list-valued route tags


class NewBenchRunRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    model_name: str
    deployment_server: str | None = None
    bench_type: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    max_concurrency: int | None = None
    max_num_batched_tokens: int | None = None
    tensor_parallel_size: int | None = None
    pipeline_parallel_size: int | None = None
    data_parallel_size: int | None = None
    kv_cache_dtype: str | None = None
    speculative_draft_model: str | None = None
    num_speculative_tokens: int | None = None
    raw_command: str | None = None
    raw_results: str | None = None
    created_by: str | None = None


class DeleteBenchRunRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    bench_run_id: str


class BenchRunResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    bench_run_id: str
    model_name: str
    deployment_server: str | None = None
    bench_type: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    max_concurrency: int | None = None
    max_num_batched_tokens: int | None = None
    tensor_parallel_size: int | None = None
    pipeline_parallel_size: int | None = None
    data_parallel_size: int | None = None
    kv_cache_dtype: str | None = None
    speculative_draft_model: str | None = None
    num_speculative_tokens: int | None = None
    raw_command: str | None = None
    raw_results: str | None = None
    created_at: datetime
    created_by: str | None = None
    updated_at: datetime
    updated_by: str | None = None


def _repository() -> BenchRunRepository:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(500, "No DB Connected")
    return BenchRunRepository(prisma_client, use_writer=True)


def _require_admin(user_api_key_dict: UserAPIKeyAuth) -> None:
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    raise HTTPException(403, "Only a proxy admin can read or change the bench run registry")


def _as_response(row: object) -> BenchRunResponse:
    fields: Final = getattr(row, "model_dump", None)
    if not callable(fields):
        raise HTTPException(500, "unexpected bench run row")
    return BenchRunResponse.model_validate(fields())


@router.post("/bench/run/new", tags=_TAGS, response_model=BenchRunResponse)
@management_endpoint_wrapper
async def new_bench_run(
    request: Request,
    data: NewBenchRunRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
) -> BenchRunResponse:
    """Record a benchmark run and the deployment configuration that produced it."""
    _require_admin(user_api_key_dict)

    model_name: Final = data.model_name.strip()
    if not model_name:
        raise HTTPException(400, "model_name is required")

    payload: Final = data.model_dump(exclude_unset=True, mode="json") | {"model_name": model_name}
    row: Final = await _repository().table.create(
        data={
            **payload,
            "updated_by": data.created_by,
        }
    )
    verbose_proxy_logger.info("bench_runs: created %s model=%s", row.bench_run_id, model_name)
    return _as_response(row)


@router.get("/bench/run/list", tags=_TAGS, response_model=Sequence[BenchRunResponse])
@management_endpoint_wrapper
async def list_bench_runs(
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
) -> tuple[BenchRunResponse, ...]:
    _require_admin(user_api_key_dict)

    rows: Final = await _repository().table.find_many(order={"created_at": "desc"})
    return tuple(_as_response(row) for row in rows)


@router.post("/bench/run/delete", tags=_TAGS, response_model=Mapping[str, bool])
@management_endpoint_wrapper
async def delete_bench_run(
    request: Request,
    data: DeleteBenchRunRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
) -> Mapping[str, bool]:
    """Delete a recorded benchmark run by its identifier."""
    _require_admin(user_api_key_dict)

    deleted: Final = await _repository().table.delete(where={"bench_run_id": data.bench_run_id})
    if deleted is None:
        raise HTTPException(404, "bench run not found")
    return MappingProxyType({"success": True})
