"""Codex Responses API requests made usable by OpenAI-compatible engines (vLLM, SGLang).

Codex in code mode does not declare its tools in the top-level ``tools`` array. It sends an ``additional_tools``
input item and leaves ``tools`` empty::

    {"tools": [],
     "input": [{"type": "additional_tools", "role": "developer",
                "tools": [{"type": "namespace", "name": "functions", "tools": [...the real tools...]}]},
               ...messages...]}

That item is not part of the public Responses schema. vLLM 0.25.x answers 400 ("cannot pickle
'pydantic_core...ValidatorIterator' object"), SGLang answers 400 ("Unsupported Responses API input item type"), and
vLLM 0.23.x / 0.26.x answer 200 but ignore the item, so the model gets no tools and silently never calls one.

``hoist_codex_additional_tools`` rewrites such a request:

1. The tools inside every ``additional_tools`` item move into ``tools``, with ``namespace`` entries flattened at any
   depth (Codex nests one per MCP server). Dropping the item alone would leave the model nothing to call.
2. ``custom`` (freeform) tools become functions taking one string argument, because the engines skip any tool whose
   type is not ``function``. That drops the tool's ``format`` grammar; its description is kept whole (Codex puts its
   entire code-mode API reference, about 15 KB, in ``exec``'s description).
3. A tool whose name is already declared is dropped with a warning, so the first declaration wins. Flattening loses
   the namespace, so two namespaces exposing the same name collide. Tools without a name (built-ins such as
   ``{"type": "web_search"}``, MCP entries) are always forwarded.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.types.llms.openai import ResponseInputParam

ADDITIONAL_TOOLS_TYPE: Final = "additional_tools"
NAMESPACE_TOOL_TYPE: Final = "namespace"
CUSTOM_TOOL_TYPE: Final = "custom"
_ENTRIES: Final = TypeAdapter(tuple[object, ...])
_FIELDS: Final = TypeAdapter(dict[str, object])


@dataclass(frozen=True, slots=True)
class HoistedCodexTools:
    input: ResponseInputParam
    tools: tuple[object, ...]


def _entries(value: object) -> tuple[object, ...]:
    try:
        return _ENTRIES.validate_python(value or ())
    except ValidationError:
        return ()


def _fields(value: object) -> Mapping[str, object] | None:
    try:
        return _FIELDS.validate_python(value)
    except ValidationError:
        return None


def _is_additional_tools_item(item: object) -> bool:
    fields: Final = _fields(item)
    return fields is not None and fields.get("type") == ADDITIONAL_TOOLS_TYPE


def _as_function(tool: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "type": "function",
        "name": tool.get("name"),
        "description": tool.get("description") or "",
        "parameters": {
            "type": "object",
            "properties": {"input": {"type": "string", "description": "Raw tool input, passed through verbatim."}},
            "required": ["input"],
        },
    }


def _flattened(entry: object) -> Iterator[Mapping[str, object]]:
    fields: Final = _fields(entry)
    if fields is None:
        return
    if fields.get("type") != NAMESPACE_TOOL_TYPE:
        yield _as_function(fields) if fields.get("type") == CUSTOM_TOOL_TYPE else fields
        return
    for member in _entries(fields.get("tools")):
        yield from _flattened(member)


def _hoisted_tools(items: Sequence[object]) -> Iterator[Mapping[str, object]]:
    for item in items:
        fields = _fields(item)
        for entry in _entries(fields.get("tools") if fields is not None else ()):
            yield from _flattened(entry)


def _declared_name(tool: object) -> str | None:
    fields: Final = _fields(tool)
    name: Final = fields.get("name") if fields is not None else None
    return name if isinstance(name, str) and name else None


def _first_declarations(existing: Sequence[object], hoisted: Sequence[Mapping[str, object]]) -> Iterator[object]:
    yield from existing
    seen: Final = {name for tool in existing if (name := _declared_name(tool)) is not None}
    for tool in hoisted:
        name = _declared_name(tool)
        if name is not None and name in seen:
            verbose_logger.warning(
                "codex_compat: dropping duplicate hoisted tool %r; a tool with that name is already declared. "
                "Namespaces are flattened, so same-named tools in different namespaces collide.",
                name,
            )
            continue
        if name is not None:
            seen.add(name)
        yield tool


def hoist_codex_additional_tools(input: str | ResponseInputParam, tools: object) -> HoistedCodexTools | None:
    """Move Codex ``additional_tools`` into ``tools``. None when the input is not a list of items or carries no such
    item, so the request is forwarded exactly as sent."""
    if isinstance(input, str):
        return None
    additional: Final = tuple(item for item in input if _is_additional_tools_item(item))
    if not additional:
        return None
    return HoistedCodexTools(
        input=[item for item in input if not _is_additional_tools_item(item)],
        tools=tuple(_first_declarations(_entries(tools), tuple(_hoisted_tools(additional)))),
    )
