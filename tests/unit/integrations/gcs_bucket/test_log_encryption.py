import asyncio
import base64
import importlib
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from litellm.integrations.gcs_bucket import gcs_logger, log_encryption, redaction
from litellm.integrations.gcs_bucket.log_encryption import (
    GCS_LOG_ENCRYPTION_KMS_KEY,
    GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE,
    GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH,
    KMSKeyReference,
    LogEncryptionConfig,
    encrypt_log_payload,
    encrypted_object_name,
    try_load_encryption_config_from_env,
)

KMS_RESOURCE: Final = (
    "projects/test-project/locations/asia-south1/keyRings/test-ring/cryptoKeys/test-key/cryptoKeyVersions/1"
)
SECRET: Final = "super-secret-marker-9f27b1"
_NOW: Final = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)


@pytest.fixture
def private_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def config(private_key: rsa.RSAPrivateKey) -> LogEncryptionConfig:
    return LogEncryptionConfig(
        public_key=private_key.public_key(),
        kms_key=KMSKeyReference.from_resource_name(KMS_RESOURCE),
    )


def _decrypt_envelope(envelope: dict, private_key: rsa.RSAPrivateKey) -> bytes:
    aes_key: Final = private_key.decrypt(
        base64.b64decode(envelope["wrapped_key"]["ciphertext"]),
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    return AESGCM(aes_key).decrypt(
        base64.b64decode(envelope["encryption"]["nonce"]),
        base64.b64decode(envelope["data"]["ciphertext"]),
        None,
    )


def _write_public_key(tmp_path, private_key: rsa.RSAPrivateKey) -> str:
    path: Final = tmp_path / "public-key.pem"
    path.write_bytes(
        private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    return str(path)


def _configure(monkeypatch: pytest.MonkeyPatch, tmp_path, private_key: rsa.RSAPrivateKey) -> None:
    monkeypatch.setenv(GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH, _write_public_key(tmp_path, private_key))
    monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE, KMS_RESOURCE)
    monkeypatch.setenv(log_encryption.GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY, "true")


def _clear_encryption_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH,
        GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE,
        GCS_LOG_ENCRYPTION_KMS_KEY,
        log_encryption.GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY,
    ):
        monkeypatch.delenv(name, raising=False)


class _GCSBaseDouble:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def construct_request_headers(self, service_account_json: object, vertex_instance: object) -> dict[str, str]:
        return {"Authorization": "Bearer token"}

    async def _log_json_data_on_gcs(
        self, headers: object, bucket_name: str, object_name: str, logging_payload: str
    ) -> None:
        self.calls.append({"bucket_name": bucket_name, "object_name": object_name, "logging_payload": logging_payload})


def _logger(monkeypatch: pytest.MonkeyPatch) -> gcs_logger.ProductionGCSLogger:
    monkeypatch.setenv("GCS_SUCCESS_BUCKET_NAME", "success-bucket")
    monkeypatch.setenv("GCS_ERROR_BUCKET_NAME", "error-bucket")
    monkeypatch.delenv("GCS_PATH_SERVICE_ACCOUNT", raising=False)
    instance: Final = gcs_logger.ProductionGCSLogger()
    instance.gcs_base = _GCSBaseDouble()
    return instance


def _success_kwargs(email: str) -> dict[str, object]:
    return {
        "model": "gpt-4o",
        "litellm_params": {"metadata": {"user_api_key_user_email": email}},
    }


def _response() -> object:
    return SimpleNamespace(
        id="chatcmpl-1",
        model="gpt-4o-2024-08-06",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="hi", tool_calls=None, function_call=None, reasoning_content=None),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=5, total_tokens=8),
        _hidden_params={"response_cost": 0.25},
    )


def _upload(
    instance: gcs_logger.ProductionGCSLogger, kwargs: dict[str, object], log_type: str = "success"
) -> dict[str, object]:
    payload: Final = (
        gcs_logger.success_payload(kwargs, _response(), 100.0, 102.5, _NOW)
        if log_type == "success"
        else gcs_logger.error_payload(kwargs, RuntimeError(SECRET), 100.0, 101.0, _NOW)
    )
    asyncio.run(instance._upload(payload=payload, bucket_name="bucket", log_type=log_type, now=_NOW))
    assert len(instance.gcs_base.calls) == 1
    return instance.gcs_base.calls[0]


class TestKMSKeyReference:
    def test_parses_a_full_resource_name_into_its_parts(self) -> None:
        reference: Final = KMSKeyReference.from_resource_name(KMS_RESOURCE)

        assert reference == KMSKeyReference(
            project="test-project",
            location="asia-south1",
            key_ring="test-ring",
            key="test-key",
            key_version="1",
        )

    @pytest.mark.parametrize(
        "resource",
        [
            "projects/p/locations/l/keyRings/r/cryptoKeys/k",
            "projects/p/keyRings/r/cryptoKeys/k/cryptoKeyVersions/1",
            "test-key",
            "",
        ],
    )
    def test_rejects_anything_that_is_not_a_key_version_resource(self, resource: str) -> None:
        with pytest.raises(ValueError, match=GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE):
            KMSKeyReference.from_resource_name(resource)


class TestLoadConfigFromEnv:
    def test_no_encryption_settings_means_the_feature_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _clear_encryption_env(monkeypatch)

        assert try_load_encryption_config_from_env() == (None, None)

    def test_a_local_key_is_refused_without_an_explicit_opt_in(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, private_key: rsa.RSAPrivateKey
    ) -> None:
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH, _write_public_key(tmp_path, private_key))
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE, KMS_RESOURCE)
        monkeypatch.setenv(log_encryption.GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY, "false")

        loaded, error = try_load_encryption_config_from_env()

        assert loaded is None
        assert error is not None
        assert log_encryption.GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY in error

    def test_a_local_key_without_a_kms_reference_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, private_key: rsa.RSAPrivateKey
    ) -> None:
        _clear_encryption_env(monkeypatch)
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH, _write_public_key(tmp_path, private_key))

        loaded, error = try_load_encryption_config_from_env()

        assert loaded is None
        assert error is not None

    def test_a_missing_key_file_is_reported_not_raised(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        _clear_encryption_env(monkeypatch)
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH, str(tmp_path / "absent.pem"))
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE, KMS_RESOURCE)
        monkeypatch.setenv(log_encryption.GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY, "true")

        loaded, error = try_load_encryption_config_from_env()

        assert loaded is None
        assert error is not None

    def test_a_non_rsa_key_is_rejected(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        _clear_encryption_env(monkeypatch)
        path: Final = tmp_path / "ec.pem"
        path.write_bytes(
            ec.generate_private_key(ec.SECP256R1())
            .public_key()
            .public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH, str(path))
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE, KMS_RESOURCE)
        monkeypatch.setenv(log_encryption.GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY, "true")

        loaded, error = try_load_encryption_config_from_env()

        assert loaded is None
        assert error is not None
        assert "RSA" in error

    def test_a_valid_local_key_loads_with_its_kms_reference(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, private_key: rsa.RSAPrivateKey
    ) -> None:
        _clear_encryption_env(monkeypatch)
        _configure(monkeypatch, tmp_path, private_key)

        loaded, error = try_load_encryption_config_from_env()

        assert error is None
        assert loaded is not None
        assert loaded.kms_key.key == "test-key"

    def test_a_full_resource_fetches_the_public_key_from_kms(
        self, monkeypatch: pytest.MonkeyPatch, private_key: rsa.RSAPrivateKey
    ) -> None:
        _clear_encryption_env(monkeypatch)
        fetched: Final[list[str]] = []

        def fake_fetch(resource_name: str) -> bytes:
            fetched.append(resource_name)
            return private_key.public_key().public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )

        monkeypatch.setattr(log_encryption, "_fetch_kms_public_key", fake_fetch)
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE, KMS_RESOURCE)

        loaded, error = try_load_encryption_config_from_env()

        assert error is None
        assert loaded is not None
        assert fetched == [KMS_RESOURCE]

    def test_a_short_key_name_resolves_through_the_adc_project(
        self, monkeypatch: pytest.MonkeyPatch, private_key: rsa.RSAPrivateKey
    ) -> None:
        _clear_encryption_env(monkeypatch)
        fetched: Final[list[str]] = []

        def fake_fetch(resource_name: str) -> bytes:
            fetched.append(resource_name)
            return private_key.public_key().public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )

        monkeypatch.setattr(log_encryption, "_fetch_kms_public_key", fake_fetch)
        monkeypatch.setattr(log_encryption, "_adc_project", lambda: "resolved-project")
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY, "gcs-log-encryption")

        loaded, error = try_load_encryption_config_from_env()

        assert error is None
        assert loaded is not None
        assert fetched == [
            "projects/resolved-project/locations/global/keyRings/gcs-logs"
            "/cryptoKeys/gcs-log-encryption/cryptoKeyVersions/1"
        ]

    def test_the_full_resource_wins_over_the_short_key_name(
        self, monkeypatch: pytest.MonkeyPatch, private_key: rsa.RSAPrivateKey
    ) -> None:
        _clear_encryption_env(monkeypatch)
        fetched: Final[list[str]] = []

        def fake_fetch(resource_name: str) -> bytes:
            fetched.append(resource_name)
            return private_key.public_key().public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )

        def fail_project() -> str:
            raise AssertionError("the short form must not be resolved when the full resource is set")

        monkeypatch.setattr(log_encryption, "_fetch_kms_public_key", fake_fetch)
        monkeypatch.setattr(log_encryption, "_adc_project", fail_project)
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY, "gcs-log-encryption")
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE, KMS_RESOURCE)

        loaded, error = try_load_encryption_config_from_env()

        assert error is None
        assert loaded is not None
        assert fetched == [KMS_RESOURCE]

    def test_a_short_key_name_that_is_a_resource_path_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _clear_encryption_env(monkeypatch)
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY, KMS_RESOURCE)

        loaded, error = try_load_encryption_config_from_env()

        assert loaded is None
        assert error is not None
        assert "bare KMS key name" in error


class TestEncryptLogPayload:
    def test_the_envelope_records_the_key_material_shape_without_the_payload(self, config: LogEncryptionConfig) -> None:
        envelope: Final = json.loads(encrypt_log_payload('{"x": 1}', config, object_name="a/b.json"))

        assert set(envelope) == {"kms", "original_filename", "metadata", "encryption", "wrapped_key", "data"}
        assert envelope["metadata"] == {}
        assert envelope["kms"] == {
            "project": "test-project",
            "location": "asia-south1",
            "key_ring": "test-ring",
            "key": "test-key",
            "key_version": "1",
        }
        assert envelope["original_filename"] == "a/b.json"
        assert envelope["encryption"]["algorithm"] == "AES-256-GCM"
        assert envelope["wrapped_key"]["algorithm"] == "RSA-OAEP-2048-SHA256"
        assert len(base64.b64decode(envelope["encryption"]["nonce"])) == 12
        assert len(base64.b64decode(envelope["wrapped_key"]["ciphertext"])) == 256
        assert envelope["data"]["encoding"] == "base64"

    def test_the_private_key_recovers_the_exact_payload(
        self, config: LogEncryptionConfig, private_key: rsa.RSAPrivateKey
    ) -> None:
        payload: Final = json.dumps({"marker": SECRET, "nested": {"a": [1, 2, 3]}})

        envelope: Final = json.loads(encrypt_log_payload(payload, config, object_name="x.json"))

        assert _decrypt_envelope(envelope, private_key).decode("utf-8") == payload

    def test_lookup_metadata_stays_readable_and_outside_the_ciphertext(
        self, config: LogEncryptionConfig, private_key: rsa.RSAPrivateKey
    ) -> None:
        metadata: Final = {"log_type": "success", "correlation_id": "corr-42", "user": "jane_doe"}
        payload: Final = json.dumps({"marker": SECRET})

        envelope: Final = json.loads(encrypt_log_payload(payload, config, object_name="x.json", metadata=metadata))

        assert envelope["metadata"] == metadata
        assert _decrypt_envelope(envelope, private_key).decode("utf-8") == payload

    def test_neither_the_envelope_nor_the_ciphertext_carries_the_plaintext(self, config: LogEncryptionConfig) -> None:
        envelope_str: Final = encrypt_log_payload(SECRET, config, object_name="x.json")

        assert SECRET not in envelope_str
        ciphertext: Final = base64.b64decode(json.loads(envelope_str)["data"]["ciphertext"])
        assert SECRET.encode() not in ciphertext

    def test_two_encryptions_of_one_payload_share_no_key_material(self, config: LogEncryptionConfig) -> None:
        first: Final = json.loads(encrypt_log_payload("same", config, object_name="x.json"))
        second: Final = json.loads(encrypt_log_payload("same", config, object_name="x.json"))

        assert first["encryption"]["nonce"] != second["encryption"]["nonce"]
        assert first["wrapped_key"]["ciphertext"] != second["wrapped_key"]["ciphertext"]
        assert first["data"]["ciphertext"] != second["data"]["ciphertext"]

    def test_a_flipped_ciphertext_bit_fails_authentication(
        self, config: LogEncryptionConfig, private_key: rsa.RSAPrivateKey
    ) -> None:
        envelope: Final = json.loads(encrypt_log_payload("payload", config, object_name="x.json"))
        tampered: Final = bytearray(base64.b64decode(envelope["data"]["ciphertext"]))
        tampered[0] ^= 0x01
        envelope["data"]["ciphertext"] = base64.b64encode(bytes(tampered)).decode("ascii")

        with pytest.raises(InvalidTag):
            _decrypt_envelope(envelope, private_key)


class TestEncryptedObjectName:
    def test_a_json_name_becomes_an_enc_json_name(self) -> None:
        assert encrypted_object_name("success/date=2026-01-01/a.json") == "success/date=2026-01-01/a.enc.json"

    def test_a_name_without_the_suffix_gets_it_appended(self) -> None:
        assert encrypted_object_name("a/b") == "a/b.enc.json"


class TestUserPart:
    def test_the_local_part_of_an_email_is_used(self) -> None:
        assert gcs_logger.gcs_filename_user_part("shaik.s@example.com") == "shaik_s"

    def test_a_missing_or_empty_email_is_unknown(self) -> None:
        assert gcs_logger.gcs_filename_user_part(None) == "unknown"
        assert gcs_logger.gcs_filename_user_part("") == "unknown"

    def test_special_characters_collapse_to_single_underscores(self) -> None:
        assert gcs_logger.gcs_filename_user_part("a+b*c@example.com") == "a_b_c"

    def test_a_local_part_of_only_special_characters_is_unknown(self) -> None:
        assert gcs_logger.gcs_filename_user_part("...@example.com") == "unknown"


class TestLoggerWiring:
    def test_an_encrypted_upload_carries_the_user_and_correlation_id_in_its_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, private_key: rsa.RSAPrivateKey
    ) -> None:
        _clear_encryption_env(monkeypatch)
        _configure(monkeypatch, tmp_path, private_key)
        instance: Final = _logger(monkeypatch)

        call: Final = _upload(instance, _success_kwargs("jane.doe@example.com"))

        name: Final = str(call["object_name"])
        assert name.startswith("success/date=2026-03-04/05-06-07_jane_doe_chatcmpl-1")
        assert name.endswith(".enc.json")
        assert SECRET not in str(call["logging_payload"])
        envelope: Final = json.loads(str(call["logging_payload"]))
        assert envelope["metadata"]["log_type"] == "success"
        assert envelope["metadata"]["correlation_id"] == "chatcmpl-1"
        assert envelope["metadata"]["user"] == "jane_doe"

    def test_the_uploaded_envelope_decrypts_to_the_log_the_proxy_built(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, private_key: rsa.RSAPrivateKey
    ) -> None:
        _clear_encryption_env(monkeypatch)
        _configure(monkeypatch, tmp_path, private_key)
        instance: Final = _logger(monkeypatch)

        call: Final = _upload(instance, _success_kwargs("jane.doe@example.com"))

        envelope: Final = json.loads(str(call["logging_payload"]))
        decrypted: Final = json.loads(_decrypt_envelope(envelope, private_key))
        assert decrypted["type"] == "SUCCESS"
        assert decrypted["model"]["used"] == "gpt-4o-2024-08-06"
        assert str(call["object_name"])[: -len(".enc.json")] + ".json" == envelope["original_filename"]

    def test_without_encryption_the_log_is_written_in_plaintext(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _clear_encryption_env(monkeypatch)
        instance: Final = _logger(monkeypatch)

        call: Final = _upload(instance, _success_kwargs("jane.doe@example.com"))

        name: Final = str(call["object_name"])
        assert name.startswith("success/date=2026-03-04/")
        assert not name.endswith(".enc.json")
        payload: Final = json.loads(str(call["logging_payload"]))
        assert payload["type"] == "SUCCESS"
        assert payload["user"]["email"] == "jane.doe@example.com"

    def test_a_misconfigured_key_writes_nothing_at_all(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        _clear_encryption_env(monkeypatch)
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH, str(tmp_path / "absent.pem"))
        monkeypatch.setenv(GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE, KMS_RESOURCE)
        monkeypatch.setenv(log_encryption.GCS_LOG_ENCRYPTION_ALLOW_LOCAL_KEY, "true")
        instance: Final = _logger(monkeypatch)

        payload: Final = gcs_logger.success_payload(_success_kwargs("a@b.c"), _response(), 100.0, 102.5, _NOW)
        asyncio.run(instance._upload(payload=payload, bucket_name="bucket", log_type="success", now=_NOW))

        assert instance.gcs_base.calls == []

    def test_a_failure_log_is_encrypted_too(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, private_key: rsa.RSAPrivateKey
    ) -> None:
        _clear_encryption_env(monkeypatch)
        _configure(monkeypatch, tmp_path, private_key)
        instance: Final = _logger(monkeypatch)

        call: Final = _upload(
            instance,
            {"model": "gpt-4o", "litellm_params": {}, "traceback_exception": SECRET},
            log_type="failure",
        )

        assert str(call["object_name"]).startswith("failure/date=2026-03-04/")
        assert SECRET not in str(call["logging_payload"])
        envelope: Final = json.loads(str(call["logging_payload"]))
        assert envelope["metadata"]["log_type"] == "failure"

    def test_an_encrypted_upload_carries_the_redacted_log_not_the_raw_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, private_key: rsa.RSAPrivateKey
    ) -> None:
        monkeypatch.setenv("GCS_REDACT_PII", "true")
        importlib.reload(redaction)
        _clear_encryption_env(monkeypatch)
        _configure(monkeypatch, tmp_path, private_key)
        instance: Final = _logger(monkeypatch)

        call: Final = _upload(instance, _success_kwargs("jane.doe@example.com"))

        envelope: Final = json.loads(str(call["logging_payload"]))
        decrypted: Final = _decrypt_envelope(envelope, private_key).decode()
        assert "jane.doe@example.com" not in decrypted
        assert "[REDACTED_PII]" in decrypted
        monkeypatch.delenv("GCS_REDACT_PII")
        importlib.reload(redaction)
