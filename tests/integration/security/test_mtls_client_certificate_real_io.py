import datetime
import ipaddress
import ssl
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    SSLCertificateError,
    _ssl_context_cache,  # pyright: ignore[reportPrivateUsage]  # each test needs contexts built from its own files
    get_ssl_configuration,
)


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _signed(
    subject: str, key: ec.EllipticCurvePrivateKey, issuer: x509.Name, issuer_key: ec.EllipticCurvePrivateKey, ca: bool
) -> x509.Certificate:
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    builder: Final = (
        x509.CertificateBuilder()
        .subject_name(_name(subject))
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
    )
    with_san: Final = (
        builder
        if ca
        else builder.add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False
        )
    )
    return with_san.sign(issuer_key, hashes.SHA256())


def _pem(certificate: x509.Certificate, key: ec.EllipticCurvePrivateKey | None = None) -> bytes:
    key_pem: Final = (
        b""
        if key is None
        else key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    return certificate.public_bytes(serialization.Encoding.PEM) + key_pem


@dataclass(frozen=True)
class _Pki:
    ca: Path
    server: Path
    client: Path
    foreign_client: Path


def _issue(directory: Path) -> _Pki:
    ca_key: Final = ec.generate_private_key(ec.SECP256R1())
    ca: Final = _signed("test-ca", ca_key, _name("test-ca"), ca_key, ca=True)
    foreign_key: Final = ec.generate_private_key(ec.SECP256R1())
    foreign_ca: Final = _signed("foreign-ca", foreign_key, _name("foreign-ca"), foreign_key, ca=True)
    paths: Final = _Pki(
        directory / "ca.pem", directory / "server.pem", directory / "client.pem", directory / "foreign-client.pem"
    )
    server_key: Final = ec.generate_private_key(ec.SECP256R1())
    client_key: Final = ec.generate_private_key(ec.SECP256R1())
    stranger_key: Final = ec.generate_private_key(ec.SECP256R1())
    _ = paths.ca.write_bytes(_pem(ca))
    _ = paths.server.write_bytes(_pem(_signed("server", server_key, ca.subject, ca_key, ca=False), server_key))
    _ = paths.client.write_bytes(_pem(_signed("client", client_key, ca.subject, ca_key, ca=False), client_key))
    _ = paths.foreign_client.write_bytes(
        _pem(_signed("stranger", stranger_key, foreign_ca.subject, foreign_key, ca=False), stranger_key)
    )
    return paths


class _Ok(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        _ = self.wfile.write(b"ok")

    def log_message(self, format: str, *args: object) -> None:
        return None


@pytest.fixture
def pki(tmp_path: Path) -> _Pki:
    return _issue(tmp_path)


@pytest.fixture
def strict_mtls_url(pki: _Pki) -> Iterator[str]:
    """An HTTPS server that refuses any client without a certificate signed by the test CA."""
    context: Final = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=str(pki.ca))
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(certfile=str(pki.server))
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _Ok)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"https://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()


@pytest.fixture(autouse=True)
def fresh_ssl_contexts(monkeypatch: pytest.MonkeyPatch, pki: _Pki) -> Iterator[None]:
    for name in ("SSL_VERIFY", "SSL_SECURITY_LEVEL", "SSL_ECDH_CURVE", "SSL_CERTIFICATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(pki.ca))
    _ssl_context_cache.clear()
    yield
    _ssl_context_cache.clear()


@pytest.mark.asyncio
async def test_the_default_async_client_presents_the_configured_client_certificate(
    monkeypatch: pytest.MonkeyPatch, pki: _Pki, strict_mtls_url: str
) -> None:
    monkeypatch.setenv("SSL_CERTIFICATE", str(pki.client))
    client: Final = AsyncHTTPHandler()
    try:
        response: Final = await client.get(strict_mtls_url)
    finally:
        await client.close()

    assert (response.status_code, response.text) == (200, "ok")


def test_the_sync_client_presents_the_configured_client_certificate(
    monkeypatch: pytest.MonkeyPatch, pki: _Pki, strict_mtls_url: str
) -> None:
    monkeypatch.setenv("SSL_CERTIFICATE", str(pki.client))
    client: Final = HTTPHandler()
    try:
        response: Final = client.get(strict_mtls_url)
    finally:
        client.close()

    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("certificate", [None, "foreign"], ids=["no-certificate", "foreign-ca"])
async def test_a_strict_server_refuses_a_client_without_a_certificate_it_trusts(
    monkeypatch: pytest.MonkeyPatch, pki: _Pki, strict_mtls_url: str, certificate: str | None
) -> None:
    if certificate is not None:
        monkeypatch.setenv("SSL_CERTIFICATE", str(pki.foreign_client))
    client: Final = AsyncHTTPHandler()
    try:
        with pytest.raises(Exception):  # noqa: B017  # aiohttp and the TLS stack name the refusal differently
            _ = await client.get(strict_mtls_url)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_a_missing_certificate_fails_closed_and_a_fixed_one_works_on_the_next_call(
    monkeypatch: pytest.MonkeyPatch, pki: _Pki, strict_mtls_url: str, tmp_path: Path
) -> None:
    pending: Final = tmp_path / "rotated-client.pem"
    monkeypatch.setenv("SSL_CERTIFICATE", str(pending))

    with pytest.raises(SSLCertificateError, match="rotated-client.pem' but the file does not exist"):
        _ = AsyncHTTPHandler()

    _ = pending.write_bytes(pki.client.read_bytes())
    client: Final = AsyncHTTPHandler()
    try:
        response: Final = await client.get(strict_mtls_url)
    finally:
        await client.close()

    assert response.status_code == 200


def _callers_context(pki: _Pki) -> ssl.SSLContext:
    return ssl.create_default_context(cafile=str(pki.ca))


def test_a_callers_ssl_context_on_the_sync_client_presents_the_configured_certificate(
    monkeypatch: pytest.MonkeyPatch, pki: _Pki, strict_mtls_url: str
) -> None:
    monkeypatch.setenv("SSL_CERTIFICATE", str(pki.client))
    client: Final = HTTPHandler(ssl_verify=_callers_context(pki))
    try:
        response: Final = client.get(strict_mtls_url)
    finally:
        client.close()

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_a_callers_ssl_context_on_the_async_client_presents_the_configured_certificate(
    monkeypatch: pytest.MonkeyPatch, pki: _Pki, strict_mtls_url: str
) -> None:
    monkeypatch.setenv("SSL_CERTIFICATE", str(pki.client))
    client: Final = AsyncHTTPHandler(ssl_verify=_callers_context(pki))
    try:
        response: Final = await client.get(strict_mtls_url)
    finally:
        await client.close()

    assert response.status_code == 200


def test_each_client_identity_gets_its_own_cached_context(monkeypatch: pytest.MonkeyPatch, pki: _Pki) -> None:
    monkeypatch.setenv("SSL_CERTIFICATE", str(pki.client))
    first: Final = get_ssl_configuration()
    again: Final = get_ssl_configuration()
    monkeypatch.setenv("SSL_CERTIFICATE", str(pki.foreign_client))
    other: Final = get_ssl_configuration()

    assert first is again
    assert other is not first


def test_an_unloadable_certificate_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, strict_mtls_url: str
) -> None:
    corrupt: Final = tmp_path / "corrupt.pem"
    _ = corrupt.write_text("-----BEGIN CERTIFICATE-----\nnot a certificate\n-----END CERTIFICATE-----\n")
    monkeypatch.setenv("SSL_CERTIFICATE", str(corrupt))

    with pytest.raises(
        SSLCertificateError, match="Failed to load the configured mTLS client certificate from '.*corrupt.pem'"
    ):
        _ = HTTPHandler()
