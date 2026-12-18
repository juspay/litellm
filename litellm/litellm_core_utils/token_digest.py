"""
The digest a virtual key is stored and looked up under.

Upstream stores SHA-256 of the key. The fork this proxy replaces stored HMAC-SHA256 keyed with
LITELLM_SALT_KEY, so its keys can only be found under that digest. LITELLM_PEPPERED_TOKEN_DIGESTS
(with LITELLM_SALT_KEY set) keeps using the fork's digest; the native auth path reads the same
settings (gateway-auth-core `TokenDigest`), so both sides always agree.
"""

import hashlib
import hmac
import os
from typing import Final

PEPPERED_DIGESTS_ENV: Final = "LITELLM_PEPPERED_TOKEN_DIGESTS"
SALT_KEY_ENV: Final = "LITELLM_SALT_KEY"


def _token_pepper() -> str | None:
    if os.getenv(PEPPERED_DIGESTS_ENV, "").strip().lower() not in ("1", "true"):
        return None
    return os.getenv(SALT_KEY_ENV) or None


def token_digest(token: str) -> str:
    pepper: Final = _token_pepper()
    if pepper is None:
        return hashlib.sha256(token.encode()).hexdigest()
    return hmac.new(pepper.encode(), token.encode(), hashlib.sha256).hexdigest()
