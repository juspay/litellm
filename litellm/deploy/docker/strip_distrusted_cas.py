"""Remove the CA roots distrusted after the eMudhra / emSign G3 advisory from every trust store the image ships.

The set matches what certifi >= 2026.10.19 and patched ca-certificates drop: the emSign family and the legacy
"AAA Certificate Services" root. A package version number is not a trustworthy signal (Wolfi shipped a
ca-certificates whose version claimed the fix while its bundle still anchored emSign ECC Root CA - G3), so this
works on certificate content:

* the system bundles (/etc/ssl/certs/ca-certificates.crt, /etc/ssl/cert.pem), the per-root source files and
  /etc/ca-certificates.conf, so a later update-ca-certificates cannot bring a root back;
* every vendored cacert bundle in the virtualenvs (botocore ships its own Mozilla snapshot that still carries
  AAA Certificate Services, and it returns whenever the dependency is bumped).

Idempotent and self-verifying: exits non-zero if any distrusted root is still present anywhere, so a base image or
dependency change that brings one back fails the image build. Run it as root in the runtime stage after the
virtualenvs are copied in.
"""

import re
import subprocess
import sys
import warnings
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Final

from cryptography import x509
from cryptography.utils import CryptographyDeprecationWarning
from cryptography.x509.oid import NameOID

DISTRUSTED_COMMON_NAME: Final = re.compile(r"^(AAA Certificate Services|emSign .*)$", re.IGNORECASE)
_PEM_BLOCK: Final = re.compile(rb"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----\n?", re.DOTALL)
_SOURCE_FILE_MARKERS: Final = ("emSign", "AAA_Certificate")
_CONF: Final = "etc/ca-certificates.conf"
_SYSTEM_BUNDLES: Final = ("etc/ssl/certs/ca-certificates.crt", "etc/ssl/cert.pem")
_SOURCE_GLOBS: Final = ("usr/share/ca-certificates/**/*.crt", "usr/local/share/ca-certificates/**/*.crt")
_VENDORED_GLOBS: Final = (
    "app/.venv/**/cacert.pem",
    "app/.venv/**/cacert.txt",
    "app/.venv/**/cacerts.pem",
    "opt/liteadmin/**/cacert.pem",
    "opt/liteadmin/**/cacert.txt",
)


def common_name(pem_block: bytes) -> str | None:
    """The subject CN of one PEM certificate; None when the block does not parse or has no CN."""
    try:
        with warnings.catch_warnings():
            # Some shipped roots have a non-positive serial; cryptography warns about each one in the build log
            warnings.simplefilter("ignore", CryptographyDeprecationWarning)
            certificate: Final = x509.load_pem_x509_certificate(pem_block)
    except ValueError:
        return None
    names: Final = certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    return str(names[0].value) if names else None


def is_distrusted(pem_block: bytes) -> bool:
    """Whether the block is one of the distrusted roots. A block that cannot be identified is kept."""
    name: Final = common_name(pem_block)
    return name is not None and DISTRUSTED_COMMON_NAME.match(name) is not None


def without_distrusted(bundle: bytes) -> bytes:
    """The bundle with every distrusted certificate removed; comments and every other certificate unchanged."""
    return _PEM_BLOCK.sub(lambda block: b"" if is_distrusted(block.group(0)) else block.group(0), bundle)


def trust_files(root: Path) -> tuple[Path, ...]:
    """Every certificate bundle or source file under `root` this script covers."""
    patterns: Final = (*_SYSTEM_BUNDLES, *_SOURCE_GLOBS, *_VENDORED_GLOBS)
    matches: Final = chain.from_iterable(root.glob(pattern) for pattern in patterns)
    return tuple(sorted({path for path in matches if path.is_file()}))


def _disable_in_conf(root: Path) -> None:
    conf: Final = root / _CONF
    if not conf.is_file():
        return
    _ = conf.write_text(
        "".join(
            f"# {line}"
            if line.strip() and not line.lstrip().startswith("#") and any(m in line for m in _SOURCE_FILE_MARKERS)
            else line
            for line in conf.read_text().splitlines(keepends=True)
        )
    )


def _delete_source_files(root: Path) -> None:
    for pattern in _SOURCE_GLOBS:
        for path in root.glob(pattern):
            if any(marker in path.name for marker in _SOURCE_FILE_MARKERS):
                path.unlink()


def _regenerate_system_bundle() -> None:
    # The direct filter below is the source of truth; regenerating only keeps the package's own tooling consistent
    try:
        _ = subprocess.run(["update-ca-certificates", "--fresh"], check=False, capture_output=True)
    except OSError:
        _ = sys.stdout.write("note: update-ca-certificates unavailable; relying on the direct filter\n")


def _certificates(root: Path) -> Iterator[tuple[Path, bytes]]:
    for path in trust_files(root):
        for block in _PEM_BLOCK.finditer(path.read_bytes()):
            yield path, block.group(0)


def surviving_distrusted(root: Path) -> tuple[str, ...]:
    """`path: CN` for every distrusted certificate still present under `root`."""
    return tuple(f"{path}: {common_name(block)}" for path, block in _certificates(root) if is_distrusted(block))


def strip(root: Path) -> int:
    """Remove the distrusted roots under `root` and return how many certificates were dropped."""
    _disable_in_conf(root)
    _delete_source_files(root)
    if root == Path("/"):
        _regenerate_system_bundle()
    removed = 0  # rebind-ok: running total across files
    for path in trust_files(root):
        before: Final = path.read_bytes()
        after: Final = without_distrusted(before)
        if after != before:
            try:
                _ = path.write_bytes(after)
            except PermissionError:
                continue  # left for surviving_distrusted to report, which fails the build
            removed += len(_PEM_BLOCK.findall(before)) - len(_PEM_BLOCK.findall(after))
    return removed


def main(root: Path = Path("/")) -> int:
    removed: Final = strip(root)
    leftovers: Final = surviving_distrusted(root)
    if leftovers:
        _ = sys.stderr.write(
            "".join(["ERROR: distrusted CA roots still present:\n", *(f"  - {item}\n" for item in leftovers)])
        )
        return 1
    _ = sys.stdout.write(
        f"OK: removed {removed} distrusted CA certificate(s) across {len(trust_files(root))} trust file(s)\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/")))
