"""Shell-free production start: raise the core-dump limit, then hand over to the image dispatcher.

The image ships this file as /app/docker/prod_entrypoint.py, the path the production deployment's command override
runs (``python3 -I docker/prod_entrypoint.py ARGS`` from /app). It does two things:

* raises RLIMIT_CORE to 6 GiB so a crashing uvicorn worker (SIGSEGV, SIGABRT) leaves a core dump. GKE COS starts
  containers with a core limit of 0, so without this the kernel never writes one. The hard limit is raised first,
  because a soft limit cannot exceed it; a process that may not raise the hard limit (a non-root user) still raises
  the soft limit up to the hard one, so a hard limit granted by the pod's securityContext is used. A failure is
  reported on stderr and never stops the start. The limit is inherited by everything exec'd after it, so it covers
  every worker the server forks. 6 GiB holds a pod's whole resident set under load while bounding the disk a
  crashloop can fill. It writes nothing until the node's kernel.core_pattern points somewhere.
* replaces itself with /app/docker-entrypoint.sh, passing every argument on, so components, ``USE_DDTRACE`` and the
  database URL assembly behave exactly as they do when the image is started without the override, and the server
  stays PID 1.

Run it with ``python3 -I`` so the writable /app/docker directory is not on the import path. It imports only the
standard library.
"""

import os
import resource
import sys
from collections.abc import Sequence
from typing import Final

CORE_LIMIT_BYTES: Final = 6 * 1024**3
IMAGE_DISPATCHER: Final = "/app/docker-entrypoint.sh"


def _try_set_core_limit(soft: int, hard: int) -> bool:
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))
    except (ValueError, OSError):
        return False
    return True


def apply_core_limit(limit: int = CORE_LIMIT_BYTES) -> int:
    """Raise RLIMIT_CORE towards ``limit`` and return the soft limit now in force; never raises."""
    if _try_set_core_limit(limit, limit):
        return limit
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    sys.stderr.write(f"prod_entrypoint: RLIMIT_CORE hard={hard}, could not raise it to {limit}\n")
    target: Final = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
    return target if _try_set_core_limit(target, hard) else soft


def main(argv: Sequence[str], dispatcher: str = IMAGE_DISPATCHER) -> None:
    apply_core_limit()
    sys.stderr.flush()
    os.execv(dispatcher, (dispatcher, *argv))


if __name__ == "__main__":
    main(sys.argv[1:])
