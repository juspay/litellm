"""Client-side hybrid encryption for uploaded GCS log payloads.

A random AES-256-GCM data key encrypts each payload and is wrapped with an RSA-OAEP (SHA-256) public
key from Cloud KMS. Only the holder of the KMS private key can unwrap it, so the proxy host writes logs
it can never read back. The envelope keeps the non-sensitive lookup fields outside the ciphertext so an
operator can still find a log by correlation id without the key.

    {
      "kms":               {"project", "location", "key_ring", "key", "key_version"},
      "original_filename": "<gcs object name>",
      "metadata":          {<non-sensitive lookup fields>},
      "encryption":        {"algorithm": "AES-256-GCM", "nonce": b64},
      "wrapped_key":       {"algorithm": "RSA-OAEP-<bits>-SHA256", "ciphertext": b64},
      "data":              {"encoding": "base64", "ciphertext": b64}
    }

Encryption is opt-in. `GCS_LOG_ENCRYPTION_KMS_KEY` takes the bare key name and resolves the project from
workload identity, with location, key ring and version from the defaults below.
`GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE` takes the full key version resource and wins over the short form,
which is the form to use whenever location, ring or version differ. The public key is fetched from the
Cloud KMS API at startup, so no key material is deployed to the host.
`GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH` overrides the fetch with a local PEM file for offline development
and tests, and is refused unless `GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY` is `true`, because a local key
silently wins over the KMS key while the envelope still records the KMS resource.
"""

import base64
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from litellm._logging import verbose_logger

GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH: Final = "GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH"
GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE: Final = "GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE"
GCS_LOG_ENCRYPTION_KMS_KEY: Final = "GCS_LOG_ENCRYPTION_KMS_KEY"
GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY: Final = "GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY"

_DEFAULT_KMS_LOCATION: Final = "global"
_DEFAULT_KMS_KEY_RING: Final = "gcs-logs"
_DEFAULT_KMS_KEY_VERSION: Final = "1"

_AES_KEY_BYTES: Final = 32
_GCM_NONCE_BYTES: Final = 12

_KMS_PUBLIC_KEY_URL: Final = "https://cloudkms.googleapis.com/v1/{}/publicKey"

_KMS_RESOURCE_PATTERN: Final = re.compile(
    r"^projects/(?P<project>[^/]+)"
    r"/locations/(?P<location>[^/]+)"
    r"/keyRings/(?P<key_ring>[^/]+)"
    r"/cryptoKeys/(?P<key>[^/]+)"
    r"/cryptoKeyVersions/(?P<key_version>[^/]+)$"
)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


@dataclass(frozen=True, slots=True)
class KMSKeyReference:
    project: str
    location: str
    key_ring: str
    key: str
    key_version: str

    @classmethod
    def from_resource_name(cls, resource_name: str) -> "KMSKeyReference":
        match: Final = _KMS_RESOURCE_PATTERN.match(resource_name.strip())
        if match is None:
            raise ValueError(
                f"{GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE} must be a full KMS key version resource "
                f"(projects/<p>/locations/<l>/keyRings/<r>/cryptoKeys/<k>/cryptoKeyVersions/<v>), "
                f"got: {resource_name!r}"
            )
        return cls(**match.groupdict())


def _fetch_kms_public_key(resource_name: str) -> bytes:
    import google.auth
    import google.auth.transport.requests
    from google.auth.credentials import Credentials
    from google.auth.exceptions import GoogleAuthError
    from requests.exceptions import RequestException

    try:
        credentials: Final[Credentials] = (  # pyright: ignore[reportUnknownVariableType]  # google.auth.default has no typed ADC return
            google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])[0]
        )
        credentials.refresh(google.auth.transport.requests.Request())
        session: Final = google.auth.transport.requests.AuthorizedSession(  # pyright: ignore[reportUnknownArgumentType]  # ADC credentials are untyped upstream
            credentials
        )
        response: Final = session.get(_KMS_PUBLIC_KEY_URL.format(resource_name), timeout=10)
    except (GoogleAuthError, RequestException) as e:
        raise ValueError(f"could not fetch Cloud KMS public key for {resource_name!r}: {e}") from e
    if response.status_code != 200:
        raise ValueError(
            f"Cloud KMS getPublicKey failed for {resource_name!r}: HTTP {response.status_code} {response.text}"
        )
    pem_text: Final = response.json().get("pem")
    if not pem_text:
        raise ValueError(f"Cloud KMS getPublicKey response for {resource_name!r} had no pem field")
    return str(pem_text).encode("utf-8")


def _adc_project() -> str:
    import google.auth
    from google.auth.exceptions import GoogleAuthError

    try:
        _, project = google.auth.default()  # pyright: ignore[reportUnknownVariableType]  # ADC's unused credential return is untyped upstream
    except GoogleAuthError as e:
        raise ValueError(
            f"{GCS_LOG_ENCRYPTION_KMS_KEY} needs a GCP project from workload identity / ADC, which failed: {e}"
        ) from e
    if not project:
        raise ValueError(
            f"ADC did not report a GCP project for {GCS_LOG_ENCRYPTION_KMS_KEY}; "
            f"set {GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE} to the full KMS resource instead"
        )
    return str(project)


def _resolve_short_key_name(key_name: str) -> str:
    if "/" in key_name:
        raise ValueError(
            f"{GCS_LOG_ENCRYPTION_KMS_KEY} takes the bare KMS key name (e.g. 'gcs-log-encryption'), "
            f"got {key_name!r}; use {GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE} for a full resource path"
        )
    return (
        f"projects/{_adc_project()}/locations/{_DEFAULT_KMS_LOCATION}"
        f"/keyRings/{_DEFAULT_KMS_KEY_RING}/cryptoKeys/{key_name}/cryptoKeyVersions/{_DEFAULT_KMS_KEY_VERSION}"
    )


def _effective_kms_resource(public_key_path: str | None, resource: str | None, key_name: str | None) -> str:
    if resource:
        return resource
    if key_name:
        return _resolve_short_key_name(key_name)
    raise ValueError(
        f"{GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH} needs {GCS_LOG_ENCRYPTION_KMS_KEY} or "
        f"{GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE} to record the key the envelope refers to"
    )


def _load_public_key_pem(public_key_path: str | None, kms_resource: str) -> bytes:
    if public_key_path is None:
        return _fetch_kms_public_key(kms_resource)
    if os.getenv(GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY, "false").lower() != "true":
        raise ValueError(
            f"{GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH} is a development-only override. A local key "
            f"silently wins over the KMS key while envelopes still record the KMS resource, "
            f"so logs get encrypted to a key KMS cannot unwrap. Set "
            f"{GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY}=true to explicitly accept this, or unset "
            f"{GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH} in production."
        )
    verbose_logger.warning(
        "GCS log encryption is using a LOCAL public key from %s; envelopes record KMS key %s. "
        "KMS will not be able to unwrap these logs.",
        public_key_path,
        kms_resource,
    )
    return Path(public_key_path).read_bytes()


def _as_rsa_public_key(pem_bytes: bytes, source: str) -> rsa.RSAPublicKey:
    public_key: Final = serialization.load_pem_public_key(pem_bytes)
    if not isinstance(public_key, rsa.RSAPublicKey):
        raise TypeError(f"{source} must contain an RSA public key")
    return public_key


@dataclass(frozen=True, slots=True)
class LogEncryptionConfig:
    public_key: rsa.RSAPublicKey
    kms_key: KMSKeyReference

    @classmethod
    def from_env(cls) -> "LogEncryptionConfig | None":
        public_key_path: Final = os.getenv(GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH)
        resource: Final = os.getenv(GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE)
        key_name: Final = os.getenv(GCS_LOG_ENCRYPTION_KMS_KEY)
        if not public_key_path and not resource and not key_name:
            return None
        kms_resource: Final = _effective_kms_resource(public_key_path, resource, key_name)
        pem_bytes: Final = _load_public_key_pem(public_key_path, kms_resource)
        return cls(
            public_key=_as_rsa_public_key(pem_bytes, public_key_path or kms_resource),
            kms_key=KMSKeyReference.from_resource_name(kms_resource),
        )


def try_load_encryption_config_from_env() -> "tuple[LogEncryptionConfig | None, str | None]":
    try:
        return LogEncryptionConfig.from_env(), None
    except (OSError, ValueError, TypeError, UnsupportedAlgorithm) as e:
        return None, str(e)


def encrypt_log_payload(
    payload: str,
    config: LogEncryptionConfig,
    object_name: str,
    metadata: "Mapping[str, str] | None" = None,
) -> str:
    aes_key: Final = os.urandom(_AES_KEY_BYTES)
    nonce: Final = os.urandom(_GCM_NONCE_BYTES)
    ciphertext: Final = AESGCM(aes_key).encrypt(nonce, payload.encode("utf-8"), None)
    wrapped_key: Final = config.public_key.encrypt(
        aes_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    envelope: Final = {
        "kms": {
            "project": config.kms_key.project,
            "location": config.kms_key.location,
            "key_ring": config.kms_key.key_ring,
            "key": config.kms_key.key,
            "key_version": config.kms_key.key_version,
        },
        "original_filename": object_name,
        "metadata": metadata or {},
        "encryption": {"algorithm": "AES-256-GCM", "nonce": _b64(nonce)},
        "wrapped_key": {
            "algorithm": f"RSA-OAEP-{config.public_key.key_size}-SHA256",
            "ciphertext": _b64(wrapped_key),
        },
        "data": {"encoding": "base64", "ciphertext": _b64(ciphertext)},
    }
    return json.dumps(envelope)


def encrypted_object_name(object_name: str) -> str:
    if object_name.endswith(".json"):
        return object_name[: -len(".json")] + ".enc.json"
    return object_name + ".enc.json"
