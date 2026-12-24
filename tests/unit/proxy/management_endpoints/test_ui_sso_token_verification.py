"""SSO tokens are trusted only after their signature checks out against the provider's JWKS, as in the fork (#280).

A token's claims decide who logged in (the id_token fallback) and what they may do (access-token team_ids and roles,
Microsoft app roles), so each is verified: the one JWKS key matching its kid, an asymmetric algorithm the token's own
header cannot choose, exp and nbf, and iss and aud when configured. Unverified decodes remain only for routing, and
even those refuse an unsecured (alg=none) token."""

import base64
import json
import time
from collections.abc import Iterator
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from litellm.proxy._types import ProxyException
from litellm.proxy.management_endpoints import ui_sso
from litellm.proxy.management_endpoints.types import CustomOpenID

_JWKS_URL: Final = "https://idp.example.test/jwks"
_ISSUER: Final = "https://idp.example.test"
_AUDIENCE: Final = "litellm-client"
_KID: Final = "signing-key-1"


def _rsa_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


_PROVIDER_KEY: Final = _rsa_key()
_ATTACKER_KEY: Final = _rsa_key()


def _jwks(key: rsa.RSAPrivateKey = _PROVIDER_KEY, kid: str = _KID) -> dict[str, object]:
    public: Final = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    return {"keys": [{**public, "kid": kid, "alg": "RS256", "use": "sig"}]}


def _token(key: object = _PROVIDER_KEY, algorithm: str = "RS256", kid: str | None = _KID, **claims: object) -> str:
    payload: Final = {
        "sub": "user-1",
        "iss": _ISSUER,
        "aud": _AUDIENCE,
        "exp": int(time.time()) + 300,
        "team_ids": ["team-a"],
        "role": "proxy_admin",
        **claims,
    }
    headers: Final = {} if kid is None else {"kid": kid}
    return jwt.encode(payload, key, algorithm=algorithm, headers=headers)


def _response(body: object, status_code: int = 200) -> MagicMock:
    response: Final = MagicMock()
    response.status_code = status_code
    response.json = MagicMock(return_value=body)
    return response


@pytest.fixture
def jwks_endpoint() -> Iterator[MagicMock]:
    """The provider's JWKS endpoint; a test may change what it answers."""
    client: Final = MagicMock()
    client.get = AsyncMock(return_value=_response(_jwks()))
    with patch.object(ui_sso, "get_async_httpx_client", return_value=client):
        yield client


@pytest.fixture
def generic_sso(monkeypatch: pytest.MonkeyPatch, jwks_endpoint: MagicMock) -> MagicMock:
    monkeypatch.setenv("GENERIC_JWKS_ENDPOINT", _JWKS_URL)
    monkeypatch.setenv("GENERIC_ISSUER", _ISSUER)
    monkeypatch.setenv("GENERIC_CLIENT_ID", _AUDIENCE)
    return jwks_endpoint


async def _verify(token: str, **constraints: object) -> dict[str, object]:
    return await ui_sso._decode_sso_id_token_verified(
        token,
        issuer=constraints.get("issuer", _ISSUER),
        audience=constraints.get("audience", _AUDIENCE),
        jwks_url=_JWKS_URL,
    )


async def test_a_token_signed_by_the_providers_key_is_trusted(jwks_endpoint: MagicMock) -> None:
    claims: Final = await _verify(_token())

    assert (claims["sub"], claims["team_ids"]) == ("user-1", ["team-a"])
    jwks_endpoint.get.assert_awaited_once_with(_JWKS_URL, follow_redirects=None)


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(_token(key=_ATTACKER_KEY), id="signed-by-another-key"),
        pytest.param(_token(iss="https://evil.example.test"), id="wrong-issuer"),
        pytest.param(_token(aud="another-app"), id="wrong-audience"),
        pytest.param(_token(exp=int(time.time()) - 60), id="expired"),
        pytest.param(_token(nbf=int(time.time()) + 3600), id="not-yet-valid"),
        pytest.param(_token(kid="unknown-kid"), id="kid-not-in-jwks"),
        pytest.param(jwt.encode({"sub": "user-1", "aud": _AUDIENCE}, None, algorithm="none"), id="alg-none"),
    ],
)
async def test_a_token_that_does_not_verify_is_refused(jwks_endpoint: MagicMock, token: str) -> None:
    with pytest.raises(jwt.exceptions.PyJWTError):
        await _verify(token)


async def test_the_token_header_cannot_pick_a_symmetric_algorithm(jwks_endpoint: MagicMock) -> None:
    """Algorithm confusion: a token whose header claims HS256 (so a verifier might HMAC it with the provider's public
    key) is refused before any key is used; only the asymmetric algorithms the fork allowed are accepted."""
    header, payload, _ = _token().split(".")
    claimed: Final = json.loads(base64.urlsafe_b64decode(header + "=" * (-len(header) % 4)))
    hs_header: Final = base64.urlsafe_b64encode(json.dumps({**claimed, "alg": "HS256"}).encode()).rstrip(b"=")
    tampered: Final = f"{hs_header.decode()}.{payload}.c2lnbmF0dXJl"

    with pytest.raises(jwt.exceptions.DecodeError, match="Unsupported id_token signature algorithm"):
        await _verify(tampered)


async def test_without_a_jwks_endpoint_verification_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENERIC_JWKS_ENDPOINT", raising=False)

    with pytest.raises(ProxyException, match="GENERIC_JWKS_ENDPOINT"):
        await ui_sso._decode_sso_id_token_verified(_token(), issuer=None, audience=None)


async def test_an_oidc_discovery_url_is_followed_to_its_jwks_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    discovery: Final = "https://idp.example.test/.well-known/openid-configuration"
    client: Final = MagicMock()
    client.get = AsyncMock(side_effect=[_response({"jwks_uri": _JWKS_URL}), _response(_jwks())])
    monkeypatch.setenv("GENERIC_JWKS_ENDPOINT", discovery)

    with patch.object(ui_sso, "get_async_httpx_client", return_value=client):
        claims: Final = await ui_sso._decode_sso_id_token_verified(_token(), issuer=_ISSUER, audience=_AUDIENCE)

    assert claims["sub"] == "user-1"
    assert [call.args[0] for call in client.get.await_args_list] == [discovery, _JWKS_URL]


async def test_a_forged_access_token_grants_no_team_or_role(generic_sso: MagicMock) -> None:
    result: Final = CustomOpenID(id="user-1", email="user@example.com", team_ids=[])
    handler: Final = MagicMock()
    handler.get_team_ids_from_jwt = MagicMock(return_value=["team-a"])

    payload: Final = await ui_sso.process_sso_jwt_access_token(_token(key=_ATTACKER_KEY), handler, result)

    assert payload is None
    handler.get_team_ids_from_jwt.assert_not_called()
    assert getattr(result, "team_ids", None) in (None, [])
    assert getattr(result, "user_role", None) is None


async def test_a_genuine_access_token_still_carries_its_teams(generic_sso: MagicMock) -> None:
    result: Final = CustomOpenID(id="user-1", email="user@example.com", team_ids=[])
    handler: Final = MagicMock()
    handler.get_team_ids_from_jwt = MagicMock(return_value=["team-a"])

    payload: Final = await ui_sso.process_sso_jwt_access_token(_token(), handler, result)

    assert payload is not None and payload["team_ids"] == ["team-a"]
    handler.get_team_ids_from_jwt.assert_called_once()


@pytest.mark.parametrize(
    ("tenant", "key", "expected"),
    [
        pytest.param("tenant-1", _PROVIDER_KEY, ["proxy_admin"], id="verified"),
        pytest.param("tenant-1", _ATTACKER_KEY, [], id="forged"),
        pytest.param(None, _PROVIDER_KEY, [], id="tenant-not-configured"),
    ],
)
async def test_microsoft_app_roles_come_only_from_a_token_the_tenant_signed(
    monkeypatch: pytest.MonkeyPatch, jwks_endpoint: MagicMock, tenant: str | None, key: object, expected: list[str]
) -> None:
    if tenant is None:
        monkeypatch.delenv("MICROSOFT_TENANT", raising=False)
    else:
        monkeypatch.setenv("MICROSOFT_TENANT", tenant)
    monkeypatch.setenv("MICROSOFT_CLIENT_ID", _AUDIENCE)
    id_token: Final = _token(key=key, iss="https://login.microsoftonline.com/tenant-1/v2.0", app_roles=["proxy_admin"])

    assert await ui_sso.MicrosoftSSOHandler.get_app_roles_from_id_token(id_token) == expected


def test_the_routing_decode_refuses_an_unsecured_token() -> None:
    unsecured: Final = jwt.encode({"sub": "user-1"}, None, algorithm="none")

    assert dict(ui_sso._decode_sso_token_claims(unsecured)) == {}
    with pytest.raises(jwt.exceptions.DecodeError, match="alg=none"):
        ui_sso._decode_sso_jwt_unverified(unsecured)


async def test_an_sso_state_is_accepted_once_and_only_if_this_proxy_minted_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cookie equality alone does not prove a PKCE login's state: an attacker who can set the cookie would pair it
    with a state of their own. So the state must carry a live minted-here entry, consumed on use (fork #280, C7.7)."""
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server

    flow_cache: Final = DualCache()
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    monkeypatch.setattr(proxy_server, "sso_flow_cache", flow_cache)

    with pytest.raises(ProxyException, match="not issued by this proxy or already used"):
        await ui_sso._consume_sso_state("attacker-chosen-state")

    await flow_cache.async_set_cache(key=ui_sso.sso_state_cache_key("minted-state"), value={"minted": True}, ttl=600)
    await ui_sso._consume_sso_state("minted-state")
    with pytest.raises(ProxyException, match="not issued by this proxy or already used"):
        await ui_sso._consume_sso_state("minted-state")


@pytest.mark.parametrize(
    ("allowed_hosts", "proxy_base_url", "expected"),
    [
        pytest.param(None, None, "/ui/", id="untrusted-host-gets-a-relative-url"),
        pytest.param("proxy.example.test", None, "https://proxy.example.test/ui/", id="allowlisted-host"),
        pytest.param(None, "https://pinned.example.test", "https://pinned.example.test/ui/", id="proxy-base-url-wins"),
    ],
)
def test_a_login_redirect_never_points_at_a_host_the_client_chose(
    monkeypatch: pytest.MonkeyPatch, allowed_hosts: str | None, proxy_base_url: str | None, expected: str
) -> None:
    """The Host header is client-controlled: building a login/SSO redirect from it would send the post-login
    redirect, and the IdP redirect_uri, to a host an attacker picked (fork #280, C4.7)."""
    from starlette.requests import Request

    from litellm.proxy.utils import get_custom_url

    for name, value in (("ALLOWED_REDIRECT_HOSTS", allowed_hosts), ("PROXY_BASE_URL", proxy_base_url)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    host: Final = (allowed_hosts or "evil.example.test").encode()
    request: Final = Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "https",
            "path": "/login",
            "server": (host.decode(), 443),
            "headers": [(b"host", host)],
            "query_string": b"",
            "client": ("203.0.113.9", 4000),
        }
    )

    assert get_custom_url(str(request.base_url), route="ui/", request=request) == expected
