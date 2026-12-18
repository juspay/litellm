"""Add the private root CA of our self-hosted inference endpoints to the image's trust bundles.

The self-hosted vLLM endpoints present certificates issued by "Juspay GPU Inference Root CA"
(juspay-gpu-root.crt). Its name constraints limit it to those endpoints' addresses. httpx and aiohttp verify
against certifi's bundle rather than the OS store, so the root is appended there, and also to the system bundle so
other clients in the image agree.

Run it as root in the runtime stage after the virtualenv is copied in and after strip_distrusted_cas.py, whose
`update-ca-certificates --fresh` rewrites the system bundle. Idempotent: a bundle that already holds the root is left
alone. Self-verifying: every bundle is loaded with `ssl` afterwards and must contain the root, or the build fails.

    python trust_private_ca.py CERT [BUNDLE ...]

With no BUNDLE it uses certifi's bundle and /etc/ssl/certs/ca-certificates.crt when that exists.
"""

import ssl
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding

SYSTEM_BUNDLE: Final = Path("/etc/ssl/certs/ca-certificates.crt")


def default_bundles() -> tuple[Path, ...]:
    import certifi

    return (Path(certifi.where()), *((SYSTEM_BUNDLE,) if SYSTEM_BUNDLE.is_file() else ()))


def _der_certificates(context: ssl.SSLContext) -> frozenset[bytes]:
    return frozenset(context.get_ca_certs(binary_form=True))


def bundle_trusts(bundle: Path, certificate: x509.Certificate) -> bool:
    """Whether OpenSSL, loading `bundle` the way a client does, ends up trusting `certificate`."""
    context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        context.load_verify_locations(cafile=str(bundle))
    except ssl.SSLError:
        return False
    return certificate.public_bytes(Encoding.DER) in _der_certificates(context)


def append_root(bundle: Path, pem: bytes) -> bool:
    """Append `pem` to `bundle` unless it is already there; return whether the file changed."""
    current: Final = bundle.read_bytes()
    if pem.strip() in current:
        return False
    separator: Final = b"" if not current or current.endswith(b"\n") else b"\n"
    _ = bundle.write_bytes(current + separator + pem.strip() + b"\n")
    return True


def trust(certificate_path: Path, bundles: Sequence[Path]) -> tuple[Path, ...]:
    """Add the root to every bundle and return the bundles that still do not trust it."""
    pem: Final = certificate_path.read_bytes()
    certificate: Final = x509.load_pem_x509_certificate(pem)
    for bundle in bundles:
        _ = append_root(bundle, pem)
    return tuple(bundle for bundle in bundles if not bundle_trusts(bundle, certificate))


def main(argv: Sequence[str]) -> int:
    if not argv:
        _ = sys.stderr.write("usage: trust_private_ca.py CERT [BUNDLE ...]\n")
        return 2
    bundles: Final = tuple(Path(arg) for arg in argv[1:]) or default_bundles()
    untrusted: Final = trust(Path(argv[0]), bundles)
    if untrusted:
        _ = sys.stderr.write(
            "".join(["ERROR: the private root CA is missing from:\n", *(f"  - {bundle}\n" for bundle in untrusted)])
        )
        return 1
    _ = sys.stdout.write(f"OK: {argv[0]} is trusted by {len(bundles)} bundle(s)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
