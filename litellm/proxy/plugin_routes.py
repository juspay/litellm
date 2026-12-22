"""
Plugin proxy routes for litellm.

Enables external services to register as plugins and be proxied through
the litellm proxy server.

Config (in litellm config.yaml general_settings):
  plugins:
    - name: my-plugin
      url: "http://localhost:3210"
      display_name: "My Plugin"
      plugin_key: "sk-..."   # optional: plugin's own auth key

Plugin iframe auth:
  The UI calls GET /api/plugins/auth-token to receive a short-lived identity
  claim ({user_id, user_role, plugin, exp}) encrypted with a per-plugin key
  derived as HMAC-SHA256(LITELLM_SALT_KEY, plugin_name).  The claim carries no
  litellm bearer token, so a compromised plugin learns only the caller's
  identity, never their credential.  LITELLM_SALT_KEY itself is never shared
  with plugins — each plugin holds only its own derived key.

  With fips_mode on, the per-plugin key is instead
  derive_key_from_salt_key(b"litellm-plugin:session-claim:", plugin_name), and
  the Fernet token is built from the FIPS provider's DRBG, AES-CBC and HMAC.
"""

import base64
import hashlib
import hmac as _hmac
import json
import os
import posixpath
import ssl
import time
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.proxy._types import PluginConfig, SpecialHeaders, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import derive_key_from_salt_key
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.repositories.user_repository import UserRepository
from litellm.types.llms.custom_http import httpxSpecialProvider

router: Final = APIRouter()


@with_config(ConfigDict(extra="allow", strict=True))
class PluginSessionClaim(TypedDict):
    plugin: NotRequired[ReadOnly[object]]
    user_id: NotRequired[ReadOnly[str]]
    user_role: NotRequired[ReadOnly[str]]
    exp: NotRequired[ReadOnly[int | float | str]]


_PLUGIN_SESSION_CLAIM: Final = TypeAdapter(PluginSessionClaim)


# Hop-by-hop headers (RFC 7230) and the litellm session cookie — never forwarded
# to a plugin backend.  Credential headers are added on top per-request from the
# canonical SpecialHeaders set so the plugin only ever authenticates via its own
# injected plugin_key.
_HOP_BY_HOP_STRIP: Final = frozenset(
    {
        "host",
        "connection",
        "transfer-encoding",
        "te",
        "trailers",
        "upgrade",
        "cookie",
    }
)


def _configured_key_header_names() -> frozenset[str]:
    """The lowercased general_settings.litellm_key_header_name, if configured.

    Read live from the proxy module (not import-time) so a custom key header set
    via config is honoured without a restart.  Returns empty when unset.
    """
    try:
        from litellm.proxy import proxy_server
    except Exception:
        return frozenset()
    general_settings: Final = getattr(proxy_server, "general_settings", None)
    if not isinstance(general_settings, Mapping):
        return frozenset()
    name: Final[object] = general_settings.get("litellm_key_header_name")
    return frozenset({name.lower()}) if isinstance(name, str) and name else frozenset()


def _request_strip_headers() -> frozenset[str]:
    """Headers to drop before forwarding a request to a plugin backend.

    Every header user_api_key_auth accepts as a litellm credential is stripped —
    Authorization, x-api-key, API-Key, x-goog-api-key, Ocp-Apim-Subscription-Key,
    x-litellm-api-key, and any configured custom key header — so a plugin can
    never be handed the caller's live litellm key (confused-deputy escalation).
    """
    return _HOP_BY_HOP_STRIP | SpecialHeaders.litellm_credential_header_names() | _configured_key_header_names()


# Headers to strip from plugin RESPONSES before returning to the browser.
# httpx already decompresses and de-chunks the body, so forwarding the wire
# encoding headers causes clients to attempt double-decompression (garbage) or
# incorrect length checks.  set-cookie is removed so plugins cannot overwrite
# litellm session cookies.
_RESPONSE_STRIP: Final = {
    "content-encoding",
    "transfer-encoding",
    "content-length",
    "set-cookie",
}


def _safe_response_headers(raw: "Mapping[str, str]") -> dict[str, str]:
    """Strip wire-encoding/cookie headers and force proxied responses inert.

    Plugin-controlled bytes are served from the litellm dashboard origin, so a
    compromised plugin could return an HTML/JS document that executes with the
    admin's session against same-origin management APIs.  A sandbox CSP forces
    the response into an opaque origin with scripts disabled, and nosniff stops
    content-type confusion from re-enabling execution.  Both are set last so a
    plugin cannot override them with its own headers.
    """
    return {
        **{k: v for k, v in raw.items() if k.lower() not in _RESPONSE_STRIP},
        "content-security-policy": "sandbox",
        "x-content-type-options": "nosniff",
    }


# In-memory plugin registry — populated from general_settings at startup
# Replaced whole on reload, so readers never see it half-built (fork #280, C10.2).
_plugin_registry: Mapping[str, PluginConfig] = MappingProxyType({})  # rebind-ok: replaced whole on reload


# ---------------------------------------------------------------------------
# Key derivation — audience-scoped per plugin so compromising one plugin
# cannot be used to forge claims for another.  LITELLM_SALT_KEY is NEVER
# shared with plugins; each plugin only receives a key derived from
# HMAC(LITELLM_SALT_KEY, plugin_name) which reveals nothing about the master.
# ---------------------------------------------------------------------------
def _plugin_fernet(plugin_name: str) -> Fernet:
    """Return a Fernet cipher whose key is scoped to a specific plugin.

    Key material: HMAC-SHA256(LITELLM_SALT_KEY, plugin_name).
    A plugin possessing its own key cannot derive the master salt or
    forge claims intended for a different plugin.

    Raises ValueError when LITELLM_SALT_KEY is unset, as in the fork (#280): an empty HMAC key would make the derived
    key publicly computable from the plugin name, so issuance and verification fail closed instead.
    """
    if fips_mode_active():
        return Fernet(base64.urlsafe_b64encode(_fips_plugin_key(plugin_name)))
    salt: Final = _plugin_salt_key()
    derived: Final = _hmac.new(salt, plugin_name.encode(), hashlib.sha256).digest()
    return Fernet(base64.urlsafe_b64encode(derived))


_FIPS_PLUGIN_KEY_LABEL: Final = b"litellm-plugin:session-claim:"
_FIPS_CLAIM_ISSUER_KEY_LABEL: Final = b"litellm-plugin:claim-issuer:"
# Purpose string for the proxy-side issuer key (fork #280, C9.2). The per-plugin Fernet key is shared with the plugin,
# so on its own it proves nothing about who minted a claim: a plugin could encrypt any payload it likes. Claims are
# also signed with a key from a distinct purpose that never leaves the proxy, so only the proxy can issue claims it
# accepts.
_CLAIM_ISSUER_PURPOSE: Final = "litellm-plugin-claim-issuer-v1:"


def _plugin_salt_key() -> bytes:
    salt: Final = os.getenv("LITELLM_SALT_KEY")
    if not salt:
        raise ValueError("LITELLM_SALT_KEY is not configured; plugin session claims are unavailable")
    return salt.encode()


def _claim_issuer_key(plugin_name: str) -> bytes:
    """The proxy-side HMAC key that signs issued claims: distinct from the plugin's Fernet key, never shared."""
    if fips_mode_active():
        return bytes.fromhex(derive_key_from_salt_key(_FIPS_CLAIM_ISSUER_KEY_LABEL, plugin_name.encode()))
    return _hmac.new(_plugin_salt_key(), (_CLAIM_ISSUER_PURPOSE + plugin_name).encode(), hashlib.sha256).digest()


def _sign_claim(plugin_name: str, ciphertext: str) -> str:
    mac: Final = _hmac.digest(_claim_issuer_key(plugin_name), ciphertext.encode(), "sha256")
    return f"{ciphertext}.{base64.urlsafe_b64encode(mac).decode().rstrip('=')}"


def _claim_signature_is_valid(plugin_name: str, token: str) -> bool:
    ciphertext, separator, mac_b64 = token.rpartition(".")
    if not separator or not mac_b64 or "." in mac_b64:
        return False
    try:
        mac: Final = base64.urlsafe_b64decode(mac_b64 + "=" * (-len(mac_b64) % 4))
    except (ValueError, TypeError):
        return False
    return _hmac.compare_digest(mac, _hmac.digest(_claim_issuer_key(plugin_name), ciphertext.encode(), "sha256"))


def _fips_plugin_key(plugin_name: str) -> bytes:
    return bytes.fromhex(derive_key_from_salt_key(_FIPS_PLUGIN_KEY_LABEL, plugin_name.encode()))


def _fips_fernet_token(key: bytes, data: bytes) -> str:
    """Encrypt data into a standard Fernet token using only the FIPS provider's DRBG, AES-128-CBC and HMAC-SHA256."""
    iv: Final = ssl.RAND_bytes(16)
    padder: Final = padding.PKCS7(128).padder()
    encryptor: Final = Cipher(algorithms.AES(key[16:]), modes.CBC(iv)).encryptor()
    ciphertext: Final = encryptor.update(padder.update(data) + padder.finalize()) + encryptor.finalize()
    body: Final = b"\x80" + int(time.time()).to_bytes(8, "big") + iv + ciphertext
    return base64.urlsafe_b64encode(body + _hmac.digest(key[:16], body, "sha256")).decode()


_CLAIM_TTL_SECONDS: Final = 30  # identity claims expire after 30 s


def issue_plugin_session_claim(plugin_name: str, user_id: str | None, user_role: str | None) -> str:
    """Issue a short-lived, audience-scoped identity claim for the plugin.

    The claim contains {user_id, user_role, plugin, exp}.  Crucially it
    contains NO litellm bearer token — the plugin can only derive the
    caller's identity, not act as them against the proxy.

    The token is <fernet-ciphertext>.<issuer-mac>, as in the fork (#280): the plugin can decrypt the Fernet layer with
    its own key, but only the proxy can compute the MAC, so a plugin can read claims and never mint one.
    """
    claim: Final = {
        "plugin": plugin_name,
        "user_id": user_id or "",
        "user_role": user_role or "",
        "exp": int(time.time()) + _CLAIM_TTL_SECONDS,
    }
    ciphertext: Final = (
        _fips_fernet_token(_fips_plugin_key(plugin_name), json.dumps(claim).encode())
        if fips_mode_active()
        else _plugin_fernet(plugin_name).encrypt(json.dumps(claim).encode()).decode()
    )
    return _sign_claim(plugin_name, ciphertext)


async def _live_user_role(user_id: str) -> str | None:
    """The user's role read now from the database, not the claim (fork #280, C6.7): a demoted, disabled or removed
    user fails verification at once instead of riding the claim's TTL."""
    if not user_id:
        return None
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # startup owns the client

    if prisma_client is None:
        return None
    try:
        row: Final = await UserRepository(prisma_client).table.find_first(where={"user_id": user_id})
    except Exception:  # noqa: BLE001  # an unreadable user row resolves no role, which refuses the claim
        return None
    if row is None or getattr(row, "disabled", False):
        return None
    return row.user_role


async def verify_plugin_session_claim(plugin_name: str, token: str) -> PluginSessionClaim:
    """Verify and decode a plugin session claim.

    Raises ValueError unless the proxy issued it (the issuer MAC, checked before anything is decrypted), the Fernet
    layer is intact, the audience matches, it has not expired, and its user still exists with a role. The returned
    claim carries that freshly read role.
    """
    if not _claim_signature_is_valid(plugin_name, token):
        raise ValueError("Plugin session claim is not proxy-issued")
    ciphertext: Final = token.rpartition(".")[0]
    try:
        raw: Final = _plugin_fernet(plugin_name).decrypt(ciphertext.encode(), ttl=_CLAIM_TTL_SECONDS)
        claim: Final = _PLUGIN_SESSION_CLAIM.validate_python(json.loads(raw))
    except (InvalidToken, Exception) as exc:
        raise ValueError("Invalid, tampered, or expired plugin session claim") from exc

    if claim.get("plugin") != plugin_name:
        raise ValueError("Plugin claim audience mismatch")
    if int(claim.get("exp", 0)) < int(time.time()):
        raise ValueError("Plugin session claim expired")
    live_role: Final = await _live_user_role(str(claim.get("user_id") or ""))
    if not live_role:
        raise ValueError("Plugin session claim user is unknown, disabled, or removed")
    return {**claim, "user_role": live_role}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def register_plugins_from_config(general_settings: dict[str, object]) -> None:
    """Replace the plugin registry from general_settings.

    Replaces (not merges) so plugins removed from config are immediately
    unreachable without requiring a process restart.
    """
    raw: Final = general_settings.get("plugins")
    entries: Final[list[object]] = raw if isinstance(raw, list) else []
    new_registry: Final = {p.name: p for p in (PluginConfig.model_validate(entry) for entry in entries)}
    # One rebind, so a reader never sees a cleared or half-filled registry (fork #280, C10.2).
    global _plugin_registry  # noqa: PLW0603  # the single rebind is the point
    _plugin_registry = MappingProxyType(new_registry)  # rebind-ok: replaced whole, never mutated


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
def plugin_proxy_target_url(plugin_url: str, path: str, query: str) -> str:
    """The upstream URL for a plugin-proxy request (fork #280, C4.3). ``..`` segments in the captured path are resolved
    first, so ``/plugin-proxy/<name>/../../admin`` cannot climb out of the plugin's configured base URL however the
    plugin's own server treats dot segments. A trailing slash is kept, since some upstreams treat /foo and /foo/
    differently."""
    normalized: Final = posixpath.normpath("/" + path).lstrip("/")
    resolved: Final = "" if normalized == "." else normalized
    keeps_slash: Final = path.endswith("/") and bool(resolved) and not resolved.endswith("/")
    target: Final = f"{plugin_url.rstrip('/')}/{resolved}{'/' if keeps_slash else ''}"
    return f"{target}?{query}" if query else target


@router.get("/api/plugins", tags=["plugins"])
async def list_plugins(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> list[dict[str, str]]:
    """Return registered plugins for authenticated UI callers.

    plugin_key is never returned — the browser never needs it (the proxy injects
    it server-side from the registry), and exposing it here would leak the
    credential into React state and DevTools.  Admin key management goes through
    the redacted /config/field/info path instead.
    """
    return [
        {
            "name": plugin.name,
            "display_name": plugin.display_name or plugin.name,
            "url": plugin.url,
        }
        for plugin in _plugin_registry.values()
    ]


@router.get("/api/plugins/auth-token", tags=["plugins"])
async def plugin_auth_token(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    plugin_name: str = "litellm-platform-plugin",
) -> dict[str, object]:
    """Issue a short-lived, audience-scoped plugin session claim.

    The claim contains {user_id, user_role, plugin, exp}.  It does NOT
    contain the caller's litellm bearer token — a compromised plugin can
    only learn the caller's identity, not impersonate them against the proxy.

    Encrypted with a key derived from HMAC(LITELLM_SALT_KEY, plugin_name),
    so each plugin holds only its own key and cannot forge claims for others.

    Requires LITELLM_SALT_KEY to be set; returns 503 otherwise.
    """
    if not os.getenv("LITELLM_SALT_KEY"):
        raise HTTPException(
            status_code=503,
            detail="LITELLM_SALT_KEY is not configured; plugin iframe auth unavailable.",
        )
    if plugin_name not in _plugin_registry:
        raise HTTPException(status_code=404, detail=f"Plugin '{plugin_name}' is not registered.")
    user_id: Final = getattr(user_api_key_dict, "user_id", None)
    user_role: Final = getattr(user_api_key_dict, "user_role", None)
    return {"session_claim": issue_plugin_session_claim(plugin_name, user_id, user_role)}


@router.api_route(
    "/plugin-proxy/{plugin_name}/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
    tags=["plugins"],
    include_in_schema=False,
)
async def plugin_proxy(
    plugin_name: str,
    path: str,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> Response:
    """Authenticated reverse-proxy to a registered plugin backend.

    Restricted to proxy_admin callers — the shared plugin_key must not be
    usable as a confused-deputy credential by regular users.  Plugin UIs
    talk to the plugin service directly via the iframe; this route is for
    administrative and server-to-server access only.

    The caller's litellm credential is stripped and replaced with the
    plugin's own plugin_key so plugins never receive a live litellm API key.
    """
    if getattr(user_api_key_dict, "user_role", None) != "proxy_admin":
        return Response(
            content="Plugin proxy access requires proxy_admin role.",
            status_code=403,
        )

    plugin: Final = _plugin_registry.get(plugin_name)
    if not plugin:
        return Response(
            content=f"Plugin '{plugin_name}' not registered",
            status_code=404,
        )

    target_url: Final = plugin_proxy_target_url(plugin.url, path, request.url.query)

    body: Final = await request.body()

    # Strip caller credentials and hop-by-hop headers from forwarded request
    strip: Final = _request_strip_headers()
    forward_headers: Final = {k: v for k, v in request.headers.items() if k.lower() not in strip}

    # Inject plugin's own credential as upstream auth (if configured)
    plugin_key: Final = plugin.plugin_key
    if plugin_key:
        forward_headers["authorization"] = f"Bearer {plugin_key}"

    # Forward caller identity so the plugin can enforce its own access control.
    # The plugin MUST NOT trust these as credentials — they are informational.
    # The plugin_key above is the only authentication mechanism.
    user_id: Final[object] = getattr(user_api_key_dict, "user_id", None)
    user_role: Final[object] = getattr(user_api_key_dict, "user_role", None)
    if user_id:
        forward_headers["x-litellm-user-id"] = str(user_id)
    if user_role:
        forward_headers["x-litellm-user-role"] = str(user_role)

    handler: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.PassThroughEndpoint)
    try:
        req: Final = handler.client.build_request(
            method=request.method,
            url=target_url,
            headers=forward_headers,
            content=body,
        )
        # Do not follow redirects — a redirect to an internal URL would allow
        # the plugin to SSRF the proxy into fetching arbitrary internal services.
        resp: Final = await handler.client.send(req, follow_redirects=False)
    except Exception:
        return Response(
            content=f"Cannot connect to plugin '{plugin_name}'.",
            status_code=502,
        )

    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers=_safe_response_headers(resp.headers),
    )
