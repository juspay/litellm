"""Signing keys and codecs for the JWTs the proxy issues to browsers and MCP clients, as the fork does (#280, C7.5).

A UI session JWT carries the user's virtual key and role: an admin credential. Signing it with the raw master key means
any place that key leaks (terminals, CI, helm values) yields forgeable sessions, and a session token could verify as a
master-key JWT elsewhere. Each purpose instead gets an HKDF-SHA256 key derived from the master key with its own info
string: deterministic, so no new secret is distributed and a master-key rotation still invalidates sessions, and a key
derived for one purpose never verifies another's tokens. The derivation matches the fork's, so sessions production
issued stay valid after the upgrade."""

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final

import jwt

from litellm.constants import LITELLM_UI_SESSION_DURATION
from litellm.litellm_core_utils.duration_parser import duration_in_seconds

UI_SESSION_HKDF_INFO: Final = b"litellm-ui-session-jwt-v1"
BYOK_SESSION_HKDF_INFO: Final = b"litellm-byok-session-jwt-v1"
SESSION_JWT_ALGORITHM: Final = "HS256"


def derive_session_key(master_key: str, info: bytes) -> bytes:
    """A purpose-bound HS256 key: HKDF-SHA256 of the master key with ``info`` naming the purpose."""
    from cryptography.hazmat.primitives import hashes  # noqa: PLC0415  # cryptography loads only when a session is signed
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: PLC0415

    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(master_key.encode())


def ui_session_signing_key(master_key: str) -> bytes:
    return derive_session_key(master_key, UI_SESSION_HKDF_INFO)


def ui_session_expiry() -> int:
    """Now plus LITELLM_UI_SESSION_DURATION, the cookie's Max-Age, as a UNIX timestamp."""
    ttl_seconds: Final = duration_in_seconds(str(LITELLM_UI_SESSION_DURATION))
    return int((datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).timestamp())


def encode_ui_session_jwt(claims: Mapping[str, object], master_key: str) -> str:
    """Sign a UI-session JWT with the UI-session key. A token without ``exp`` gets now + LITELLM_UI_SESSION_DURATION,
    so its validity is bounded on the server and not only by the browser's cookie expiry (fork #280, C9.8); a
    short-lived token (onboarding) keeps its own."""
    signed: Final = dict(claims) if "exp" in claims else {**claims, "exp": ui_session_expiry()}
    return jwt.encode(signed, ui_session_signing_key(master_key), algorithm=SESSION_JWT_ALGORITHM)


def decode_ui_session_jwt(
    token: str, master_key: str, *, verify_exp: bool = True, require_exp: bool = True
) -> dict[str, object]:
    """Verify a token from :func:`encode_ui_session_jwt`, raising PyJWT's errors. A UI session is an admin credential,
    so a token with no ``exp`` is refused unless a caller opts out."""
    options: Final[dict[str, object]] = {"verify_aud": False, "require": ["exp"] if require_exp else []}
    if not verify_exp:
        options["verify_exp"] = False
    return jwt.decode(token, ui_session_signing_key(master_key), algorithms=[SESSION_JWT_ALGORITHM], options=options)


def encode_byok_session_jwt(claims: Mapping[str, object], master_key: str) -> str:
    """Sign a BYOK MCP session JWT with its own key, so it can never verify as a UI session or the reverse."""
    return jwt.encode(
        dict(claims), derive_session_key(master_key, BYOK_SESSION_HKDF_INFO), algorithm=SESSION_JWT_ALGORITHM
    )


def session_signing_keys(master_key: str) -> tuple[bytes, ...]:
    """Every key a JWT the proxy issued to a browser or MCP client may be signed with."""
    return (ui_session_signing_key(master_key), derive_session_key(master_key, BYOK_SESSION_HKDF_INFO))
