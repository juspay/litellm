import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.guardrails.usage_tracking import process_spend_logs_guardrail_usage


def _prisma() -> MagicMock:
    prisma = MagicMock()
    prisma.db.litellm_spendlogguardrailindex.create_many = AsyncMock()
    prisma.db.litellm_dailyguardrailmetrics.upsert = AsyncMock()
    return prisma


def _spend_log(guardrail_information: list) -> dict:
    return {
        "request_id": "req-1",
        "startTime": "2026-12-01T10:00:00+00:00",
        "metadata": json.dumps({"standard_logging_guardrail_information": guardrail_information}),
    }


@pytest.mark.asyncio
async def test_guardrail_entries_with_non_string_ids_never_reach_prisma():
    injected = {"not": {"equals": "x"}}
    prisma = _prisma()

    await process_spend_logs_guardrail_usage(
        prisma_client=prisma,
        logs_to_process=[
            _spend_log(
                [
                    {"guardrail_id": injected, "guardrail_status": "success"},
                    {"guardrail_name": injected, "guardrail_status": "success"},
                    {"guardrail_id": "g-policy", "policy_id": injected, "guardrail_status": "success"},
                    {"guardrail_id": "g-status", "guardrail_status": injected},
                    "not-an-entry",
                    {"guardrail_id": "g-legit", "policy_id": "p-1", "guardrail_status": "guardrail_intervened"},
                ]
            )
        ],
    )

    index_rows = prisma.db.litellm_spendlogguardrailindex.create_many.await_args.kwargs["data"]
    assert [(row["request_id"], row["guardrail_id"], row["policy_id"]) for row in index_rows] == [
        ("req-1", "g-legit", "p-1")
    ]
    prisma.db.litellm_dailyguardrailmetrics.upsert.assert_awaited_once()
    upsert = prisma.db.litellm_dailyguardrailmetrics.upsert.await_args.kwargs
    assert upsert["where"] == {"guardrail_id_date": {"guardrail_id": "g-legit", "date": "2026-12-01"}}
    assert upsert["data"]["create"]["blocked_count"] == 1
