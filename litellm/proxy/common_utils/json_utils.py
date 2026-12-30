import json
import re
from typing import Any, Final, NoReturn

from fastapi.responses import JSONResponse
from pydantic_core import to_json

_SURROGATE_ESCAPE: Final = re.compile(r"\\u[dD][89a-fA-F]")


def _reject_constant(constant: str) -> NoReturn:
    raise ValueError(f"{constant} is not valid JSON")


def strict_json_loads(data: bytes | str) -> Any:
    """
    Parse JSON with the standard library, rejecting what RFC 8259 forbids.

    Every malformed input (invalid UTF-8, NaN/Infinity, unpaired surrogate escapes,
    nesting past the recursion limit) raises json.JSONDecodeError.
    """
    try:
        text: Final = data if isinstance(data, str) else data.decode("utf-8")
        parsed: Final = json.loads(text, parse_constant=_reject_constant)
        if _SURROGATE_ESCAPE.search(text) is not None:
            json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        return parsed
    except json.JSONDecodeError:
        raise
    except (ValueError, RecursionError) as e:
        raise json.JSONDecodeError(str(e), "", 0) from e


def compact_json_dumps(data: object) -> bytes:
    """Serialize to compact UTF-8 JSON bytes, writing NaN and Infinity as null."""
    return to_json(data, inf_nan_mode="null")


class CompactJSONResponse(JSONResponse):
    def render(self, content: object) -> bytes:
        return compact_json_dumps(content)
