"""Session JWTs are signed with purpose-bound HKDF keys and the session cookie carries the fork's attributes (#280).

The keys derive from the master key exactly as the fork derives them, so a session production issued still verifies
after the upgrade, while a token signed with the raw master key, or with another purpose's key, does not."""

import time
from typing import Final

import jwt
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.requests import Request

from litellm.proxy.common_utils import session_cookie_utils as sessions

_MASTER_KEY: Final = "sk-master-key-for-session-tests"


def _fork_key(info: bytes) -> bytes:
    """The key the fork's session_cookie_utils derives for ``info``."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(_MASTER_KEY.encode())


def test_a_ui_session_the_fork_issued_still_verifies() -> None:
    fork_token: Final = jwt.encode(
        {"user_id": "u1", "exp": int(time.time()) + 600}, _fork_key(b"litellm-ui-session-jwt-v1"), algorithm="HS256"
    )

    assert sessions.decode_ui_session_jwt(fork_token, _MASTER_KEY)["user_id"] == "u1"


@pytest.mark.parametrize(
    "signing_key",
    [
        pytest.param(_MASTER_KEY, id="raw-master-key"),
        pytest.param(_fork_key(b"litellm-byok-session-jwt-v1"), id="byok-key"),
    ],
)
def test_a_session_signed_with_any_other_key_is_refused(signing_key: object) -> None:
    """A token signed with the raw master key (what this branch minted before) or with the BYOK key is not a UI
    session: a leaked master-key JWT or a BYOK token can never be replayed as an admin session."""
    forged: Final = jwt.encode({"user_id": "u1", "exp": int(time.time()) + 600}, signing_key, algorithm="HS256")

    with pytest.raises(jwt.InvalidSignatureError):
        sessions.decode_ui_session_jwt(forged, _MASTER_KEY)


def test_a_byok_session_never_verifies_as_a_ui_session() -> None:
    byok: Final = sessions.encode_byok_session_jwt({"type": "byok_session", "exp": int(time.time()) + 600}, _MASTER_KEY)

    assert jwt.decode(byok, _fork_key(b"litellm-byok-session-jwt-v1"), algorithms=["HS256"])["type"] == "byok_session"
    with pytest.raises(jwt.InvalidSignatureError):
        sessions.decode_ui_session_jwt(byok, _MASTER_KEY)


def test_every_ui_session_carries_an_expiry_and_one_without_is_refused() -> None:
    """A UI session is an admin credential, so its validity is bounded on the server (fork #280, C9.8)."""
    issued: Final = sessions.encode_ui_session_jwt({"user_id": "u1"}, _MASTER_KEY)
    short_lived: Final = sessions.encode_ui_session_jwt({"user_id": "u1", "exp": 1_900_000_000}, _MASTER_KEY)
    unbounded: Final = jwt.encode({"user_id": "u1"}, _fork_key(b"litellm-ui-session-jwt-v1"), algorithm="HS256")

    assert sessions.decode_ui_session_jwt(issued, _MASTER_KEY)["exp"] > time.time()
    assert sessions.decode_ui_session_jwt(short_lived, _MASTER_KEY)["exp"] == 1_900_000_000
    with pytest.raises(jwt.MissingRequiredClaimError):
        sessions.decode_ui_session_jwt(unbounded, _MASTER_KEY)


def _https_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "path": "/v2/login",
            "server": ("proxy.example.test", 443),
            "headers": [(b"host", b"proxy.example.test")],
            "query_string": b"",
            "client": ("203.0.113.9", 4000),
        }
    )


@pytest.mark.parametrize(
    ("response", "forced", "http_only"),
    [
        pytest.param(JSONResponse({}), None, True, id="json-login-is-httponly"),
        pytest.param(RedirectResponse("/ui"), None, False, id="sso-redirect-stays-readable"),
        pytest.param(RedirectResponse("/ui"), "true", True, id="forced-httponly"),
        pytest.param(JSONResponse({}), "false", False, id="forced-readable"),
    ],
)
def test_the_session_cookie_carries_the_forks_attributes(
    monkeypatch: pytest.MonkeyPatch, response: object, forced: str | None, http_only: bool
) -> None:
    from litellm.constants import LITELLM_UI_SESSION_DURATION
    from litellm.litellm_core_utils.duration_parser import duration_in_seconds
    from litellm.proxy.management_endpoints.ui_sso import set_session_token_cookie

    if forced is None:
        monkeypatch.delenv("LITELLM_UI_SESSION_COOKIE_HTTPONLY", raising=False)
    else:
        monkeypatch.setenv("LITELLM_UI_SESSION_COOKIE_HTTPONLY", forced)

    set_session_token_cookie(response, _https_request(), "session-jwt")

    cookie: Final = response.headers["set-cookie"].lower()
    assert f"max-age={duration_in_seconds(str(LITELLM_UI_SESSION_DURATION))}" in cookie
    assert "secure" in cookie and "samesite=lax" in cookie
    assert ("httponly" in cookie) is http_only


async def test_mcp_still_recognises_a_session_the_proxy_issued(monkeypatch: pytest.MonkeyPatch) -> None:
    """MCP strips a bearer LiteLLM issued before forwarding upstream; a session signed with the derived key is still
    one of ours."""
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import _bearer_is_litellm_credential

    monkeypatch.setattr(proxy_server, "master_key", _MASTER_KEY)
    ui_session: Final = sessions.encode_ui_session_jwt({"user_id": "u1"}, _MASTER_KEY)
    byok: Final = sessions.encode_byok_session_jwt({"type": "byok_session"}, _MASTER_KEY)
    foreign: Final = jwt.encode({"sub": "u1"}, "someone-elses-secret", algorithm="HS256")

    assert await _bearer_is_litellm_credential(ui_session)
    assert await _bearer_is_litellm_credential(byok)
    assert not await _bearer_is_litellm_credential(foreign)


def _debug_request(cookies: dict[str, str]) -> Request:
    header: Final = "; ".join(f"{name}={value}" for name, value in cookies.items()).encode()
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "https",
            "path": "/sso/debug/login",
            "server": ("proxy.example.test", 443),
            "headers": [(b"host", b"proxy.example.test"), *([(b"cookie", header)] if header else [])],
            "query_string": b"",
        }
    )


@pytest.mark.parametrize(
    ("enabled", "cookies", "status"),
    [
        pytest.param(False, {"token": "ADMIN"}, 404, id="not-opted-in"),
        pytest.param(True, {}, 401, id="no-session"),
        pytest.param(True, {"token": "FORGED"}, 401, id="session-signed-with-the-master-key"),
        pytest.param(True, {"token": "USER"}, 403, id="not-a-proxy-admin"),
        pytest.param(True, {"token": "ADMIN"}, None, id="proxy-admin"),
    ],
)
def test_sso_debug_pages_need_an_opt_in_and_a_proxy_admin_session(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, cookies: dict[str, str], status: int | None
) -> None:
    """The debug pages render IdP responses, so production keeps them off unless an operator opts in, and then only
    a proxy admin's browser may use them (fork #280, C7.2)."""
    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.ui_sso import _require_sso_debug_access

    monkeypatch.setattr(proxy_server, "master_key", _MASTER_KEY)
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_sso_debug": enabled})
    tokens: Final = {
        "ADMIN": sessions.encode_ui_session_jwt({"user_role": "proxy_admin"}, _MASTER_KEY),
        "USER": sessions.encode_ui_session_jwt({"user_role": "internal_user"}, _MASTER_KEY),
        "FORGED": jwt.encode(
            {"user_role": "proxy_admin", "exp": int(time.time()) + 60}, _MASTER_KEY, algorithm="HS256"
        ),
    }
    request: Final = _debug_request({name: tokens[value] for name, value in cookies.items()})

    if status is None:
        _require_sso_debug_access(request)
        return
    with pytest.raises(HTTPException) as refused:
        _require_sso_debug_access(request)
    assert refused.value.status_code == status


def test_the_sso_debug_page_renders_only_allowlisted_claims() -> None:
    from litellm.proxy.management_endpoints.ui_sso import _SSO_DEBUG_CLAIM_ALLOWLIST, _OAUTH_TOKEN_FIELDS

    assert {"sub", "email", "groups", "roles", "team_id"} <= _SSO_DEBUG_CLAIM_ALLOWLIST
    assert not (_SSO_DEBUG_CLAIM_ALLOWLIST & _OAUTH_TOKEN_FIELDS)
    assert "employee_ssn" not in _SSO_DEBUG_CLAIM_ALLOWLIST
