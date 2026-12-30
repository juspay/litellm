import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pytest
from prisma.fields import Json
from prisma.models import LiteLLM_SpendLogs
from pydantic import BaseModel

from litellm.proxy.db.column_types import (
    ScalarColumn,
    conform_spend_log_columns,
    load_spend_log_scalar_columns,
    scalar_columns_from_model,
    spend_log_scalar_columns,
)

_SCHEMA_SCALAR_TYPES = ("String", "Int", "Float", "DateTime", "Boolean")


def _schema_spend_log_scalar_fields() -> frozenset[str]:
    schema = (Path(__file__).resolve().parents[4] / "litellm" / "proxy" / "schema.prisma").read_text()
    block = schema.split("model LiteLLM_SpendLogs {", 1)[1].split("\n}", 1)[0]
    return frozenset(
        parts[0]
        for parts in (line.split() for line in block.splitlines())
        if len(parts) >= 2 and parts[1].rstrip("?") in _SCHEMA_SCALAR_TYPES
    )


def test_spend_log_columns_are_derived_from_generated_prisma_model():
    columns = spend_log_scalar_columns()

    assert columns == scalar_columns_from_model(LiteLLM_SpendLogs)
    assert frozenset(columns) == _schema_spend_log_scalar_fields()
    assert columns["request_id"] == ScalarColumn(empty="", optional=False)
    assert columns["spend"] == ScalarColumn(empty=0.0, optional=False)
    assert columns["total_tokens"] == ScalarColumn(empty=0, optional=False)
    assert columns["startTime"] == ScalarColumn(empty=datetime(1970, 1, 1, tzinfo=timezone.utc), optional=False)
    assert columns["end_user"] == ScalarColumn(empty="", optional=True)
    assert columns["cache_read_input_tokens"] == ScalarColumn(empty=0, optional=True)
    assert columns["completionStartTime"].optional is True
    assert not {"metadata", "request_tags", "messages", "response", "proxy_server_request"} & set(columns)
    assert not {"litellm_call_id", "created_at", "updated_at"} & set(columns)


def test_new_model_field_is_picked_up_without_a_hand_maintained_list():
    class ExtendedSpendLogs(BaseModel):
        request_id: str
        new_scalar_column: Optional[str] = None
        new_flag: bool = False
        new_json_column: Optional[Json] = None

    columns = load_spend_log_scalar_columns(lambda: ExtendedSpendLogs)

    assert columns == {
        "request_id": ScalarColumn(empty="", optional=False),
        "new_scalar_column": ScalarColumn(empty="", optional=True),
        "new_flag": ScalarColumn(empty=False, optional=False),
    }


def test_missing_generated_prisma_client_fails_loudly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "prisma.models", None)

    with pytest.raises(RuntimeError, match="prisma generate"):
        load_spend_log_scalar_columns()


def test_conform_logs_error_with_request_id_and_column_but_not_value(caplog: pytest.LogCaptureFixture):
    secret = "attacker-payload-do-not-log"
    row = {"request_id": "req-123", "end_user": {"$computed": secret}, "spend": [1], "model": "gpt-4o-mini"}

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        conformed = conform_spend_log_columns(row)

    assert conformed == {"request_id": "req-123", "end_user": None, "spend": 0.0, "model": "gpt-4o-mini"}
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert sorted(r.getMessage().split("column ")[1].split(" ")[0] for r in errors) == ["end_user", "spend"]
    assert all("request_id=req-123" in r.getMessage() for r in errors)
    assert all(secret not in r.getMessage() for r in errors)


def test_conform_leaves_clean_row_untouched_and_silent(caplog: pytest.LogCaptureFixture):
    row = {"request_id": "req-1", "end_user": "alice", "metadata": '{"a": 1}', "request_tags": '["t"]'}

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        conformed = conform_spend_log_columns(row)

    assert conformed is row
    assert not [r for r in caplog.records if r.levelno == logging.ERROR]
