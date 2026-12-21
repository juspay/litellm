"""A 500 that never echoes the exception behind it (fork #308, CWE-209)."""

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger


def internal_error(log_message: str, exc: BaseException) -> HTTPException:
    """Build a 500 with a constant, caller-safe detail while logging the real exception server-side. Raw
    Prisma/psycopg exception text (table names, connection details, SQL fragments) must not reach API callers."""
    verbose_proxy_logger.exception(log_message, exc)
    return HTTPException(status_code=500, detail="Internal server error")
