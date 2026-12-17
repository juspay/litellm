"""The image build drops the CA roots distrusted after the eMudhra / emSign G3 advisory, by content."""

import datetime
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

_DOCKER_DIR: Final = Path(__file__).resolve().parents[2] / "litellm" / "deploy" / "docker"


def _load_script() -> ModuleType:
    spec: Final = importlib.util.spec_from_file_location(
        "strip_distrusted_cas", _DOCKER_DIR / "strip_distrusted_cas.py"
    )
    assert spec is not None and spec.loader is not None
    module: Final = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strip_distrusted_cas: Final = _load_script()


def _root_ca(common_name: str) -> bytes:
    key: Final = ec.generate_private_key(ec.SECP256R1())
    name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    certificate: Final = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    return certificate.public_bytes(serialization.Encoding.PEM)


EMSIGN_G3: Final = _root_ca("emSign ECC Root CA - G3")
AAA: Final = _root_ca("AAA Certificate Services")
KEPT: Final = _root_ca("ISRG Root X1")
_SYSTEM_BUNDLE: Final = "etc/ssl/certs/ca-certificates.crt"
_BOTOCORE: Final = "app/.venv/lib/python3.13/site-packages/botocore/cacert.pem"
_LITEADMIN_CERTIFI: Final = "opt/liteadmin/lib/python3.13/site-packages/certifi/cacert.pem"


def _image(tmp_path: Path) -> Path:
    files: Final = {
        _SYSTEM_BUNDLE: KEPT + EMSIGN_G3 + AAA,
        _BOTOCORE: b"# botocore snapshot\n\n" + AAA + KEPT,
        _LITEADMIN_CERTIFI: EMSIGN_G3 + KEPT,
        "usr/share/ca-certificates/mozilla/emSign_ECC_Root_CA_-_G3.crt": EMSIGN_G3,
        "usr/share/ca-certificates/mozilla/ISRG_Root_X1.crt": KEPT,
        "etc/ca-certificates.conf": (
            b"# Mozilla roots\nmozilla/emSign_ECC_Root_CA_-_G3.crt\n"
            b"mozilla/AAA_Certificate_Services.crt\nmozilla/ISRG_Root_X1.crt\n"
        ),
    }
    for relative, content in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_bytes(content)
    return tmp_path


def test_every_trust_store_in_the_image_loses_the_distrusted_roots_and_keeps_the_rest(tmp_path: Path) -> None:
    root: Final = _image(tmp_path)

    assert strip_distrusted_cas.main(root) == 0

    assert (root / _SYSTEM_BUNDLE).read_bytes() == KEPT
    assert (root / _BOTOCORE).read_bytes() == b"# botocore snapshot\n\n" + KEPT
    assert (root / _LITEADMIN_CERTIFI).read_bytes() == KEPT
    assert not (root / "usr/share/ca-certificates/mozilla/emSign_ECC_Root_CA_-_G3.crt").exists()
    assert (root / "usr/share/ca-certificates/mozilla/ISRG_Root_X1.crt").read_bytes() == KEPT
    assert (root / "etc/ca-certificates.conf").read_text() == (
        "# Mozilla roots\n# mozilla/emSign_ECC_Root_CA_-_G3.crt\n"
        "# mozilla/AAA_Certificate_Services.crt\nmozilla/ISRG_Root_X1.crt\n"
    )
    assert strip_distrusted_cas.surviving_distrusted(root) == ()


def test_a_second_run_finds_nothing_left_to_remove(tmp_path: Path) -> None:
    root: Final = _image(tmp_path)
    assert strip_distrusted_cas.strip(root) == 4  # two in the system bundle, one in each vendored bundle

    assert strip_distrusted_cas.strip(root) == 0
    assert strip_distrusted_cas.main(root) == 0


def test_a_distrusted_root_that_cannot_be_removed_fails_the_build(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root: Final = _image(tmp_path)
    (root / _BOTOCORE).chmod(0o444)

    assert strip_distrusted_cas.main(root) == 1

    assert re.search(r"botocore/cacert\.pem: AAA Certificate Services", capsys.readouterr().err)


@pytest.mark.parametrize("block", [b"-----BEGIN CERTIFICATE-----\nnot base64\n-----END CERTIFICATE-----\n", KEPT])
def test_a_certificate_it_cannot_identify_or_does_not_distrust_is_kept(block: bytes) -> None:
    assert strip_distrusted_cas.without_distrusted(block) == block


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.fips"])
def test_the_runtime_image_strips_after_the_virtualenvs_arrive_and_before_dropping_root(dockerfile: str) -> None:
    lines: Final = (_DOCKER_DIR / dockerfile).read_text().splitlines()
    runtime: Final = max(i for i, line in enumerate(lines) if line.startswith("FROM ") and " AS runtime" in line)
    venv_copy: Final = next(i for i, line in enumerate(lines) if line.startswith("COPY --from=builder /app/.venv "))
    strip_run: Final = next(
        i for i, line in enumerate(lines) if line.startswith("RUN python /tmp/strip_distrusted_cas.py")
    )
    final_user: Final = max(i for i, line in enumerate(lines) if line.startswith("USER "))

    assert runtime < venv_copy < strip_run < final_user
    assert "!litellm/deploy/docker/strip_distrusted_cas.py" in (_DOCKER_DIR / f"{dockerfile}.dockerignore").read_text()
