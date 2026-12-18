"""The image step that makes the self-hosted inference endpoints' private root CA trusted.

The real-I/O tests issue their own name-constrained root (the shipped root's private key is not in the repo), add it
to a copy of certifi's bundle with the same code the image runs, and call a local HTTPS server through LiteLLM's own
HTTP client resolving its CA bundle the default way.
"""

import datetime
import ipaddress
import shutil
import ssl
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final

import certifi
import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from litellm.deploy.docker import trust_private_ca
from litellm.deploy.docker.strip_distrusted_cas import is_distrusted
from litellm.llms.custom_httpx.http_handler import (
    HTTPHandler,
    _ssl_context_cache,  # pyright: ignore[reportPrivateUsage]  # each test needs contexts built from its own bundle
)

DOCKER_DIR: Final = Path(trust_private_ca.__file__).resolve().parent
SHIPPED_ROOT: Final = DOCKER_DIR / "juspay-gpu-root.crt"
SCRIPT: Final = DOCKER_DIR / "trust_private_ca.py"
_INFERENCE_ENDPOINTS: Final = (
    "115.112.206.148",
    "115.112.206.149",
    "115.112.206.224",
    "115.112.206.225",
    "103.42.51.195",
)


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


@dataclass(frozen=True)
class _Pki:
    root: Path
    server: Path


def _issue(directory: Path) -> _Pki:
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    root_key: Final = ec.generate_private_key(ec.SECP256R1())
    server_key: Final = ec.generate_private_key(ec.SECP256R1())
    root: Final = (
        x509.CertificateBuilder()
        .subject_name(_name("test inference root"))
        .issuer_name(_name("test inference root"))
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.NameConstraints(
                permitted_subtrees=[x509.IPAddress(ipaddress.ip_network("127.0.0.1/32"))], excluded_subtrees=None
            ),
            critical=True,
        )
        .sign(root_key, hashes.SHA256())
    )
    server: Final = (
        x509.CertificateBuilder()
        .subject_name(_name("inference"))
        .issuer_name(root.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(root_key, hashes.SHA256())
    )
    paths: Final = _Pki(directory / "root.crt", directory / "server.pem")
    _ = paths.root.write_bytes(root.public_bytes(serialization.Encoding.PEM))
    _ = paths.server.write_bytes(
        server.public_bytes(serialization.Encoding.PEM)
        + server_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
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
def inference_url(pki: _Pki) -> Iterator[str]:
    context: Final = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.load_cert_chain(certfile=str(pki.server))
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _Ok)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"https://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()


@pytest.fixture
def certifi_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A writable copy of certifi's bundle that LiteLLM's HTTP client resolves as its default CA bundle."""
    bundle: Final = tmp_path / "cacert.pem"
    _ = shutil.copyfile(certifi.where(), bundle)
    for name in ("SSL_VERIFY", "SSL_CERT_FILE", "SSL_CERTIFICATE", "SSL_SECURITY_LEVEL", "SSL_ECDH_CURVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(certifi, "where", lambda: str(bundle))
    _ssl_context_cache.clear()
    yield bundle
    _ssl_context_cache.clear()


def _get(url: str) -> httpx.Response:
    client: Final = HTTPHandler()
    try:
        return client.get(url)
    finally:
        client.close()


def test_litellm_reaches_an_endpoint_signed_by_the_root_only_once_the_root_is_added(
    pki: _Pki, inference_url: str, certifi_copy: Path
) -> None:
    with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
        _ = _get(inference_url)
    _ssl_context_cache.clear()

    untrusted: Final = trust_private_ca.trust(pki.root, (certifi_copy,))
    response: Final = _get(inference_url)

    assert untrusted == ()
    assert (response.status_code, response.text) == (200, "ok")


def test_a_bundle_without_a_final_newline_still_trusts_every_root_it_had_and_the_new_one(
    pki: _Pki, certifi_copy: Path
) -> None:
    _ = certifi_copy.write_bytes(certifi_copy.read_bytes().rstrip(b"\n"))
    before: Final = ssl.create_default_context(cafile=str(certifi_copy)).cert_store_stats()["x509_ca"]

    untrusted: Final = trust_private_ca.trust(pki.root, (certifi_copy,))

    assert untrusted == ()
    assert ssl.create_default_context(cafile=str(certifi_copy)).cert_store_stats()["x509_ca"] == before + 1


def test_running_the_step_twice_leaves_the_bundle_as_the_first_run_wrote_it(pki: _Pki, certifi_copy: Path) -> None:
    _ = trust_private_ca.trust(pki.root, (certifi_copy,))
    after_first: Final = certifi_copy.read_bytes()

    _ = trust_private_ca.trust(pki.root, (certifi_copy,))

    assert certifi_copy.read_bytes() == after_first
    assert after_first.count(pki.root.read_bytes().strip()) == 1


def test_the_script_fails_the_build_when_a_bundle_does_not_end_up_trusting_the_root(tmp_path: Path, pki: _Pki) -> None:
    unreadable: Final = tmp_path / "broken.pem"
    _ = unreadable.write_bytes(b"-----BEGIN CERTIFICATE-----\nnot base64\n")

    result: Final = subprocess.run(
        (sys.executable, "-I", str(SCRIPT), str(pki.root), str(unreadable)),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert result.returncode == 1
    assert result.stderr == f"ERROR: the private root CA is missing from:\n  - {unreadable}\n"


def test_the_script_reports_success_for_every_bundle_it_trusted(tmp_path: Path, pki: _Pki) -> None:
    bundles: Final = (tmp_path / "a.pem", tmp_path / "b.pem")
    for bundle in bundles:
        _ = shutil.copyfile(certifi.where(), bundle)

    result: Final = subprocess.run(
        (sys.executable, "-I", str(SCRIPT), str(pki.root), *map(str, bundles)),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert (result.returncode, result.stdout) == (0, f"OK: {pki.root} is trusted by 2 bundle(s)\n")


def test_the_shipped_root_is_the_name_constrained_inference_ca_and_survives_the_distrust_strip() -> None:
    pem: Final = SHIPPED_ROOT.read_bytes()
    root: Final = x509.load_pem_x509_certificate(pem)
    constraints: Final = root.extensions.get_extension_for_class(x509.NameConstraints).value
    permitted: Final = tuple(
        str(name.value.network_address)
        for name in constraints.permitted_subtrees or ()
        if isinstance(name, x509.IPAddress) and isinstance(name.value, ipaddress.IPv4Network)
    )

    assert root.subject.rfc4514_string() == "CN=Juspay GPU Inference Root CA,O=Juspay,C=IN"
    assert root.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is True
    assert permitted == _INFERENCE_ENDPOINTS
    assert is_distrusted(pem) is False


@pytest.mark.parametrize("dockerfile", ("Dockerfile", "Dockerfile.fips"))
def test_each_image_adds_the_root_after_the_distrust_strip_and_before_dropping_root(dockerfile: str) -> None:
    lines: Final = (DOCKER_DIR / dockerfile).read_text().splitlines()
    ignore: Final = (DOCKER_DIR / f"{dockerfile}.dockerignore").read_text().splitlines()
    step: Final = (
        "RUN python /tmp/trust_private_ca.py /usr/local/share/ca-certificates/juspay-gpu-root.crt"
        " && rm /tmp/trust_private_ca.py"
    )

    assert (
        "COPY litellm/deploy/docker/juspay-gpu-root.crt /usr/local/share/ca-certificates/juspay-gpu-root.crt" in lines
    )
    assert lines.index("RUN python /tmp/strip_distrusted_cas.py && rm /tmp/strip_distrusted_cas.py") < lines.index(step)
    assert lines.index(step) < lines.index("USER 65532:65532")
    assert {"!litellm/deploy/docker/trust_private_ca.py", "!litellm/deploy/docker/juspay-gpu-root.crt"} <= set(ignore)
