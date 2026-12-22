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
from jwt.types import Options

from litellm.constants import LITELLM_UI_SESSION_DURATION
from litellm.litellm_core_utils.duration_parser import duration_in_seconds

UI_SESSION_HKDF_INFO: Final = b"litellm-ui-session-jwt-v1"
BYOK_SESSION_HKDF_INFO: Final = b"litellm-byok-session-jwt-v1"
SESSION_JWT_ALGORITHM: Final = "HS256"


def derive_session_key(master_key: str, info: bytes) -> bytes:
    """A purpose-bound HS256 key: HKDF-SHA256 of the master key with ``info`` naming the purpose.

    The derived key is always 256 bits, so in fips_mode the 112-bit HMAC key floor is applied to the master key it
    comes from, as it was when the master key signed sessions directly."""
    from litellm.proxy.common_utils.fips import fips_mode_active  # noqa: PLC0415  # fips imports the http stack
    from litellm.proxy.common_utils.fips_sigv4 import MIN_HMAC_KEY_BYTES  # noqa: PLC0415  # beside fips_mode_active

    if fips_mode_active() and len(master_key.encode()) < MIN_HMAC_KEY_BYTES:
        raise jwt.InvalidKeyError("fips_mode is on and needs an HMAC key of at least 112 bits")
    from cryptography.hazmat.primitives import hashes  # noqa: PLC0415  # loaded only when signing
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: PLC0415  # loaded only when signing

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
) -> Mapping[str, object]:
    """Verify a token from :func:`encode_ui_session_jwt`, raising PyJWT's errors. A UI session is an admin credential,
    so a token with no ``exp`` is refused unless a caller opts out."""
    options: Final = Options(verify_aud=False, verify_exp=verify_exp, require=["exp"] if require_exp else [])
    return jwt.decode(token, ui_session_signing_key(master_key), algorithms=[SESSION_JWT_ALGORITHM], options=options)


def byok_session_signing_key(master_key: str) -> bytes:
    return derive_session_key(master_key, BYOK_SESSION_HKDF_INFO)


def encode_byok_session_jwt(claims: Mapping[str, object], master_key: str) -> str:
    """Sign a BYOK MCP session JWT with its own key, so it can never verify as a UI session or the reverse."""
    return jwt.encode(dict(claims), byok_session_signing_key(master_key), algorithm=SESSION_JWT_ALGORITHM)


def session_signing_keys(master_key: str) -> tuple[bytes, ...]:
    """Every key a JWT the proxy issued to a browser or MCP client may be signed with."""
    return (ui_session_signing_key(master_key), byok_session_signing_key(master_key))
