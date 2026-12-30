import json

import pytest

from litellm.proxy.common_utils.json_utils import CompactJSONResponse, compact_json_dumps, strict_json_loads


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{",
        b'{"a": 1,}',
        b'{"a": NaN}',
        b'{"a": -Infinity}',
        b'{"a": "\xff"}',
        b"\xef\xbb\xbf{}",
        '{"a": 1}'.encode("utf-16"),
        b'{"a": "\\ud83d"}',
        b'{"a": "\\ude00\\ud83d"}',
        b'{"\\uD83D": 1}',
        b"[" * 200_000 + b"]" * 200_000,
        b"9" * 5_000,
    ],
)
def test_strict_json_loads_rejects_malformed_input(body):
    with pytest.raises(json.JSONDecodeError):
        strict_json_loads(body)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"a": [1, 2.5, null, true]}', {"a": [1, 2.5, None, True]}),
        ('{"a": "\u00e9"}', {"a": "\u00e9"}),
        ('{"a": "\u00e9"}'.encode(), {"a": "\u00e9"}),
        (b'{"a": "\\ud83d\\ude00"}', {"a": "\U0001f600"}),
        (b'{"a": "C:\\\\ud83d"}', {"a": "C:\\ud83d"}),
    ],
)
def test_strict_json_loads_accepts_valid_input(body, expected):
    assert strict_json_loads(body) == expected


def test_compact_json_dumps_matches_wire_format():
    payload = {"id": "x", "choices": [{"index": 0, "delta": {"content": "h\u00e9 \U0001f600"}}]}
    dumped = compact_json_dumps(payload)
    assert dumped == '{"id":"x","choices":[{"index":0,"delta":{"content":"h\u00e9 \U0001f600"}}]}'.encode()
    assert strict_json_loads(dumped) == payload


def test_compact_json_response_writes_non_finite_numbers_as_null():
    response = CompactJSONResponse({"embedding": [0.5, float("nan"), float("inf")], 1: "a"})
    assert response.body == b'{"embedding":[0.5,null,null],"1":"a"}'
    assert response.headers["content-type"] == "application/json"
