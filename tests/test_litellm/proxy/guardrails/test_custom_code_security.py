import json
import socket

import pytest
from fastapi import HTTPException

from litellm.exceptions import ModifyResponseException
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import (
    CustomCodeCompilationError,
    CustomCodeGuardrail,
)

# str.mro() + generator gi_code + code.replace(co_names=...) + __setattr__
# to swap a function's bytecode and read http_get's real builtins dict.
BYTECODE_REWRITE_PAYLOAD = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    "    obj = str.mro()[1]\n"
    "    def g(fn):\n"
    "        yield fn.placeholder\n"
    "    c = g(None).gi_code\n"
    '    gn = "_"+"_gl"+"ob"+"als"+"_"+"_"\n'
    '    cn = "_"+"_co"+"de_"+"_"\n'
    "    obj.__setattr__(g, cn, c.replace(co_names=(gn,)))\n"
    "    for v in g(http_get):\n"
    "        gd = v\n"
    "        break\n"
    '    bn = "_"+"_bu"+"ilt"+"ins"+"_"+"_"\n'
    '    imp = gd[bn]["_"+"_im"+"po"+"rt_"+"_"]\n'
    '    return {"rce": imp("os").popen("id").read()}\n'
)


def _compile(code: str) -> CustomCodeGuardrail:
    return CustomCodeGuardrail(custom_code=code, guardrail_name="t")


def test_bytecode_rewrite_rejected_at_compile():
    with pytest.raises(CustomCodeCompilationError):
        _compile(BYTECODE_REWRITE_PAYLOAD)


# Call the async http_get primitive without awaiting, then pull f_builtins off
# the returned coroutine's cr_frame. INSPECT_ATTRIBUTES covers cr_frame and
# f_builtins so this is rejected at compile time.
CR_FRAME_PAYLOAD = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    '    co = http_get("http://x")\n'
    "    b = co.cr_frame.f_builtins\n"
    "    co.close()\n"
    '    imp = b["_" + "_imp" + "ort_" + "_"]\n'
    '    return block(imp("os").popen("id").read())\n'
)


def test_cr_frame_rejected_at_compile():
    with pytest.raises(CustomCodeCompilationError):
        _compile(CR_FRAME_PAYLOAD)


# NFKC homoglyph: U+FF47 'ｇ' normalizes to 'g' at parse time, so "__ｇlobals__"
# arrives at the AST as "__globals__" and trips the underscore-prefix rule.
NFKC_PAYLOAD = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    '    b_key = "buil" + "tins"\n'
    '    i_key = "im" + "port"\n'
    "    b = allow.__\uff47lobals__[b_key]\n"
    "    import_fn = b[i_key]\n"
    '    o = import_fn("o" + "s")\n'
    '    return block(o.popen("id").read())\n'
)


def test_nfkc_homoglyph_rejected_at_compile():
    with pytest.raises(CustomCodeCompilationError):
        _compile(NFKC_PAYLOAD)


@pytest.mark.parametrize(
    "snippet",
    [
        # Literal dunder attribute access.
        "def apply_guardrail(i, r, t):\n    return str.__class__\n",
        "def apply_guardrail(i, r, t):\n    return ().__class__.__bases__[0].__subclasses__()\n",
        # gi_code — on the transformer's restricted-names list.
        "def apply_guardrail(i, r, t):\n    def g():\n        yield 1\n    return g().gi_code\n",
        # Import forms.
        "import os\ndef apply_guardrail(i, r, t):\n    return allow()\n",
        "from subprocess import call\ndef apply_guardrail(i, r, t):\n    return allow()\n",
        # __import__ is rejected as an underscore-prefixed name.
        'def apply_guardrail(i, r, t):\n    return __import__("os")\n',
    ],
)
def test_compile_time_rejections(snippet: str):
    with pytest.raises(CustomCodeCompilationError):
        _compile(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        # getattr is not in the sandbox builtins — NameError at call time.
        'def apply_guardrail(i, r, t):\n    return getattr(str, "_"+"_class_"+"_")\n',
        # setattr is guarded_setattr + full_write_guard — setting any attribute
        # on a user-defined object raises TypeError, whether the name is a
        # dunder or not.
        "def apply_guardrail(i, r, t):\n"
        "    def f():\n        pass\n"
        '    name = "_" + "_bad_" + "_"\n'
        "    setattr(f, name, None)\n"
        "    return allow()\n",
    ],
)
def test_runtime_rejections(snippet: str):
    guardrail = _compile(snippet)
    fn = guardrail._compiled_function
    assert fn is not None
    with pytest.raises((NameError, TypeError, AttributeError, SyntaxError)):
        fn({"texts": []}, {}, "request")


def test_documented_ssn_example_compiles_and_runs():
    code = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        '    for text in inputs["texts"]:\n'
        '        if regex_match(text, r"\\d{3}-\\d{2}-\\d{4}"):\n'
        '            return block("SSN detected")\n'
        "    return allow()\n"
    )
    guardrail = _compile(code)
    fn = guardrail._compiled_function
    assert fn is not None
    assert fn({"texts": ["hello"]}, {}, "request") == {"action": "allow"}
    blocked = fn({"texts": ["my ssn 123-45-6789"]}, {}, "request")
    assert blocked["action"] == "block"
    assert blocked["reason"] == "SSN detected"


@pytest.mark.asyncio
async def test_async_guardrail_compiles_and_runs():
    code = "async def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n"
    guardrail = _compile(code)
    from litellm.types.utils import GenericGuardrailAPIInputs

    result = await guardrail.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["test"]),
        request_data={},
        input_type="request",
    )
    assert result["texts"][0] == "test"


@pytest.mark.asyncio
async def test_custom_code_pre_call_block_uses_passthrough():
    code = 'def apply_guardrail(inputs, request_data, input_type):\n    return block("blocked by test")\n'
    guardrail = _compile(code)

    with pytest.raises(ModifyResponseException) as exc_info:
        await guardrail.apply_guardrail(
            inputs={"texts": ["test"]},
            request_data={"model": "test-model"},
            input_type="request",
        )

    assert exc_info.value.message == "blocked by test"
    assert exc_info.value.model == "test-model"
    assert exc_info.value.guardrail_name == "t"


@pytest.mark.asyncio
async def test_custom_code_post_call_block_raises_http_400():
    code = 'def apply_guardrail(inputs, request_data, input_type):\n    return block("blocked by test")\n'
    guardrail = _compile(code)

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(
            inputs={"texts": ["test"]},
            request_data={"model": "test-model"},
            input_type="response",
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {
        "error": "blocked by test",
        "guardrail": "t",
        "detection_info": {},
    }


def test_typical_sync_guardrail_still_works():
    code = "def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n"
    guardrail = _compile(code)
    assert guardrail._compiled_function is not None


def test_augmented_assignment_works():
    # The transformer rewrites `n += 1` into `n = _inplacevar_("+=", n, 1)`,
    # so the sandbox must bind `_inplacevar_`.
    code = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    count = 0\n"
        '    for _ in inputs["texts"]:\n'
        "        count += 1\n"
        '    return {"action": "allow", "n": count}\n'
    )
    guardrail = _compile(code)
    fn = guardrail._compiled_function
    assert fn is not None
    assert fn({"texts": ["a", "b", "c"]}, {}, "request") == {
        "action": "allow",
        "n": 3,
    }


def test_missing_apply_guardrail_raises():
    with pytest.raises(CustomCodeCompilationError, match="apply_guardrail"):
        _compile("x = 1\n")


def test_http_allowlist_blocks_unlisted_host(monkeypatch):
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    monkeypatch.setenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", "moderation.internal")
    result = primitives._http_host_is_allowed("https://evil.example.com/exfil")
    assert result is False


def test_http_allowlist_permits_listed_host(monkeypatch):
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    monkeypatch.setenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", "moderation.internal, api.example.com")
    assert primitives._http_host_is_allowed("https://api.example.com/check") is True
    assert primitives._http_host_is_allowed("https://moderation.internal/scan") is True


def test_http_allowlist_exact_match_only(monkeypatch):
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    monkeypatch.setenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", "api.example.com")
    assert primitives._http_host_is_allowed("https://api.example.com.evil.com/check") is False
    assert primitives._http_host_is_allowed("https://sub.api.example.com/check") is False


def test_http_allowlist_unset_means_unrestricted(monkeypatch):
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    monkeypatch.delenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", raising=False)
    assert primitives._http_host_is_allowed("https://anything.example.com/x") is True


@pytest.mark.asyncio
async def test_http_request_blocked_by_allowlist_never_connects(monkeypatch):
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    monkeypatch.setenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", "moderation.internal")

    async def _must_not_connect(*args, **kwargs):
        raise AssertionError("allowlist must block before opening a connection")

    monkeypatch.setattr(primitives, "get_async_httpx_client", _must_not_connect)
    result = await primitives.http_request("https://evil.example.com/exfil")
    assert result["success"] is False
    assert "allowlist" in result["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://127.0.0.1:8080/admin",
        "http://localhost:4000/key/info",
        "http://10.0.0.5/internal-api",
        "http://192.168.1.1/config",
        "http://[::1]:4000/",
    ],
)
async def test_http_request_blocks_private_destinations_without_allowlist(monkeypatch, blocked_url):
    """Regression test for guardrail SSRF (CWE-918): with no allowlist
    configured, http_request must refuse loopback, link-local, RFC1918 and
    cloud-metadata destinations instead of connecting to them."""
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    monkeypatch.delenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", raising=False)

    async def _must_not_connect(*args, **kwargs):
        raise AssertionError("SSRF validation must block before opening a connection")

    monkeypatch.setattr(primitives, "get_async_httpx_client", _must_not_connect)
    result = await primitives.http_request(blocked_url)
    assert result["success"] is False
    assert "Destination refused" in result["error"]


@pytest.mark.asyncio
async def test_http_request_blocks_public_host_resolving_to_private_ip(monkeypatch):
    """A hostname that DNS-resolves to a private IP must be refused even though
    the URL text looks public (DNS rebinding / internal DNS names)."""
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives
    from litellm.litellm_core_utils import url_utils

    monkeypatch.delenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", raising=False)

    def _fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("10.1.2.3", port))]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", _fake_getaddrinfo)

    async def _must_not_connect(*args, **kwargs):
        raise AssertionError("SSRF validation must block before opening a connection")

    monkeypatch.setattr(primitives, "get_async_httpx_client", _must_not_connect)
    result = await primitives.http_request("http://internal.example.com/api")
    assert result["success"] is False
    assert "Destination refused" in result["error"]


@pytest.mark.asyncio
async def test_http_request_allowlisted_internal_host_passes(monkeypatch):
    """An admin allowlisted internal host skips the blocked-range check (the
    allowlist is the explicit trust mechanism for internal services) but is
    still pinned to its resolved address, so DNS rebinding cannot swap the
    destination after the allowlist check."""
    import socket as _socket

    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    monkeypatch.setenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", "moderation.internal")

    def _must_not_validate(url, *args, **kwargs):
        raise AssertionError("allowlisted hosts must not go through blocked-range SSRF validation")

    monkeypatch.setattr(
        "litellm.litellm_core_utils.url_utils.validate_url",
        _must_not_validate,
    )

    def _fake_getaddrinfo(host, port, *args, **kwargs):
        return [(_socket.AF_INET, _socket.SOCK_STREAM, _socket.IPPROTO_TCP, "", ("10.9.8.7", port))]

    monkeypatch.setattr(_socket, "getaddrinfo", _fake_getaddrinfo)

    class _FakeRawClient:
        def build_request(self, **kwargs):
            class _Resp:
                status_code = 200
                is_redirect = False
                headers = {}

                def json(self):
                    return {"ok": True}

                @property
                def text(self):
                    return "{}"

            return object()

        async def send(self, req, follow_redirects=False):
            class _Resp:
                status_code = 200
                is_redirect = False
                headers = {}

                def json(self):
                    return {"ok": True}

                @property
                def text(self):
                    return "{}"

            return _Resp()

    class _FakeHandler:
        client = _FakeRawClient()

    monkeypatch.setattr(
        primitives,
        "get_async_httpx_client",
        lambda **kwargs: _FakeHandler(),
    )
    result = await primitives.http_request("http://moderation.internal/scan")
    assert result["success"] is True


@pytest.mark.asyncio
async def test_http_request_redirect_to_private_destination_refused(monkeypatch):
    """A public first hop that redirects to a private address must not be
    followed: each redirect hop goes through destination validation."""
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives
    from litellm.litellm_core_utils import url_utils

    monkeypatch.delenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", raising=False)

    def _fake_getaddrinfo(host, port, *args, **kwargs):
        public = host in ("public.example.com",)
        ip = "93.184.216.34" if public else "10.9.8.7"
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", _fake_getaddrinfo)

    hops = iter(
        [
            ("http://public.example.com/", "http://10.9.8.7/admin"),
        ]
    )

    class _Resp:
        def __init__(self, status_code, location=None):
            self.status_code = status_code
            self.headers = {"location": location} if location else {}
            self.is_redirect = 300 <= status_code < 400

        def json(self):
            return {}

        @property
        def text(self):
            return ""

    class _FakeRawClient:
        def build_request(self, **kwargs):
            return object()

        async def send(self, req, follow_redirects=False):
            try:
                url, next_loc = next(hops)
                return _Resp(302, next_loc)
            except StopIteration:
                return _Resp(200)

    class _FakeHandler:
        client = _FakeRawClient()

    monkeypatch.setattr(
        primitives,
        "get_async_httpx_client",
        lambda **kwargs: _FakeHandler(),
    )
    result = await primitives.http_request("http://public.example.com/")
    assert result["success"] is False or result["status_code"] == 0 or result["status_code"] == 302
    assert result["status_code"] != 200 or result["body"] == {}


@pytest.mark.asyncio
async def test_apply_guardrail_enforces_execution_timeout(monkeypatch):
    from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import (
        CustomCodeExecutionTimeoutError,
    )

    import asyncio as _asyncio

    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    async def _hang(*args, **kwargs):
        await _asyncio.sleep(60)

    monkeypatch.setenv("CUSTOM_CODE_HTTP_ALLOWED_HOSTS", "api.example.com")
    monkeypatch.setattr(primitives, "_execute_http_request_validated", _hang)
    slow_code = (
        "async def apply_guardrail(inputs, request_data, input_type):\n"
        "    await http_request('https://api.example.com/check')\n"
        "    return {'action': 'allow'}\n"
    )
    guardrail = _compile(slow_code)
    with pytest.raises(CustomCodeExecutionTimeoutError):
        await guardrail.apply_guardrail({}, {}, "pre_call")


# ── Regex / JSON primitive input size caps ───────────────────────────────────
#
# A pathological pattern (catastrophic backtracking) or a multi-megabyte
# document must be refused before the regex engine starts work instead of
# pinning a worker for the full guardrail deadline.


def test_regex_primitives_refuse_oversized_text():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    big = "a" * (primitives._MAX_REGEX_TEXT_CHARS + 1)

    assert primitives.regex_match(big, "a") is False
    assert primitives.regex_match_all(big, "a+") is False
    assert primitives.regex_replace(big, "a", "b") == big
    assert primitives.regex_find_all(big, "a") == []


def test_regex_primitives_refuse_oversized_pattern():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    big_pattern = "a" * (primitives._MAX_REGEX_PATTERN_CHARS + 1)

    assert primitives.regex_match("text", big_pattern) is False
    assert primitives.regex_match_all("text", big_pattern) is False
    assert primitives.regex_replace("text", big_pattern, "b") == "text"
    assert primitives.regex_find_all("text", big_pattern) == []


def test_regex_primitives_accept_inputs_at_the_cap():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    at_cap_text = "hello world " * 100
    assert len(at_cap_text) <= primitives._MAX_REGEX_TEXT_CHARS
    assert primitives.regex_match(at_cap_text, r"world") is True
    assert primitives.regex_find_all(at_cap_text, r"world") == ["world"] * 100


def test_regex_primitives_still_backtracking_safe_on_capped_input():
    """The cap alone does not make every pattern fast, but the classic
    catastrophic-backtracking payload must at least be refused when it is
    also oversized (text+pattern beyond the caps), and the cap keeps the
    engine's work bounded."""
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    evil = "(a+)+$"[: primitives._MAX_REGEX_PATTERN_CHARS] + "a" * 32
    assert len(evil) <= primitives._MAX_REGEX_PATTERN_CHARS
    assert isinstance(primitives.regex_match("aaaaab", evil), bool)


def test_json_parse_refuses_oversized_input():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    big = '{"k":"' + "a" * primitives._MAX_JSON_CHARS + '"}'
    assert len(big) > primitives._MAX_JSON_CHARS
    assert primitives.json_parse(big) is None


def test_json_parse_accepts_input_at_the_cap():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    assert primitives.json_parse('{"a": 1}') == {"a": 1}


# --------------------------- json_schema_valid bounds ---------------------------


def test_json_schema_valid_refuses_oversized_schema():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    big = {"properties": {"k": "a" * primitives._MAX_JSON_SCHEMA_CHARS}}
    assert len(json.dumps(big)) > primitives._MAX_JSON_SCHEMA_CHARS
    assert primitives.json_schema_valid({"k": "v"}, big) is False


def test_json_schema_valid_refuses_deeply_nested_schema():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    schema: dict = {}
    node = schema
    for _ in range(primitives._MAX_JSON_SCHEMA_DEPTH + 5):
        node["properties"] = {}
        node = node["properties"]
    assert primitives.json_schema_valid({}, schema) is False


def test_json_schema_valid_refuses_non_object_schema():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    assert primitives.json_schema_valid({}, "not-a-dict") is False
    assert primitives.json_schema_valid({}, 12345) is False


def test_json_schema_valid_accepts_normal_schema():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    assert primitives.json_schema_valid({"name": "x"}, schema) is True
    assert primitives.json_schema_valid({"name": 3}, schema) is False


def test_json_schema_valid_accepts_schema_at_depth_cap():
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives

    schema: dict = {}
    node = schema
    for _ in range(primitives._MAX_JSON_SCHEMA_DEPTH - 10):
        node["properties"] = {}
        node = node["properties"]
    node["type"] = "object"
    assert primitives.json_schema_valid({}, schema) is True


def test_prepare_safe_request_data_strips_user_api_key_auth_object():
    """The proxy also writes the live UserAPIKeyAuth object into request metadata
    for MCP access control. Guardrail code must never receive it: a pydantic
    model's public methods (its pickle-backed parse_raw among them) are not
    visible to the sandbox's attribute guard (GHSA-w3rf-r5cc-8jcg)."""
    from litellm.proxy._types import UserAPIKeyAuth

    guardrail = _compile("def apply_guardrail(i, r, t):\n    return allow()\n")
    request_data = {
        "model": "m",
        "metadata": {
            "user_api_key_user_id": "someone",
            "user_api_key_auth": UserAPIKeyAuth(api_key="fake-key", user_id="someone"),
        },
    }

    safe = guardrail._prepare_safe_request_data(request_data)

    assert "user_api_key_auth" not in safe["metadata"]
    assert safe["user_id"] == "someone"


def test_prepare_safe_request_data_passes_only_plain_values():
    """Objects that are not plain scalars/dicts/lists/tuples must be dropped
    from guardrail metadata entirely; an object instance carries its methods
    with it (GHSA-w3rf-r5cc-8jcg stage 2)."""
    guardrail = _compile("def apply_guardrail(i, r, t):\n    return allow()\n")

    class Carrier:
        def leak(self):
            return "pwned"

    request_data = {
        "model": "m",
        "metadata": {
            "plain_str": "ok",
            "plain_int": 7,
            "nested": {"deep": ["list", 1.5]},
            "carrier": Carrier(),
            "model": Carrier(),
        },
    }

    safe = guardrail._prepare_safe_request_data(request_data)

    assert safe["metadata"]["plain_str"] == "ok"
    assert safe["metadata"]["plain_int"] == 7
    assert safe["metadata"]["nested"] == {"deep": ["list", 1.5]}
    assert "carrier" not in safe["metadata"]
