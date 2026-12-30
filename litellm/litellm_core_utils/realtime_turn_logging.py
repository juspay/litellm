"""Per-turn accumulation for realtime transcription logs.

Realtime WebSocket sessions can contain multiple assistant responses, tool
calls, and user interjections. This helper keeps the turn segmentation logic
out of the upstream-owned ``realtime_streaming.py`` module; the streaming layer
only forwards ordered client/backend events here.
"""

import json
import time
from typing import Any, Dict, List, Optional, Union


def _realtime_content_text(content: Any) -> str:
    """Extract text/transcript content from a realtime message content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return ""

    parts: List[str] = []
    for part in content:
        if isinstance(part, str):
            if part:
                parts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        transcript = part.get("transcript")
        text = part.get("text")
        part_text = transcript if isinstance(transcript, str) and transcript else text
        if isinstance(part_text, str) and part_text:
            parts.append(part_text)
    return "".join(parts)


def _realtime_assistant_message_text(item: Dict[str, Any]) -> str:
    if item.get("type") not in (None, "message"):
        return ""
    if item.get("role") not in (None, "assistant"):
        return ""
    text = _realtime_content_text(item.get("content"))
    if not text:
        transcript = item.get("transcript")
        if isinstance(transcript, str):
            text = transcript
    return text


def _realtime_tool_calls_from_response(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    tool_calls: List[Dict[str, Any]] = []
    output = response.get("output")
    if not isinstance(output, list):
        return tool_calls
    for item in output:
        if isinstance(item, dict) and item.get("type") == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id", ""),
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", "{}"),
                    },
                }
            )
    return tool_calls


def _as_dict(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return value
    if isinstance(value, (str, bytes)):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump()
        except Exception:
            return None
        return dumped if isinstance(dumped, dict) else None
    return None


class RealtimeTurnLogAccumulator:
    """Accumulate realtime events into one log per completed user turn.

    A turn closes on a non-cancelled/non-failed assistant response with no tool
    calls. Tool-call responses and user interruptions remain intermediate.
    Each turn record is self-contained: it repeats the active system
    instructions and session tools, but contains only the messages accumulated
    since the previous completed turn. Empty sessions produce no turn records.
    """

    def __init__(self) -> None:
        self._turn_logs: List[Dict[str, Any]] = []
        self._pending_messages: List[Dict[str, Any]] = []
        self._pending_results: List[Dict[str, Any]] = []
        self._active_instructions: Optional[str] = None
        self._turn_started_at: Optional[float] = None
        self._turn_last_event_at: Optional[float] = None
        self._turn_index = 0
        self.session_tools: List[Dict[str, Any]] = []
        self.session_tool_choice: Optional[Any] = None
        self._tools_observed = False
        self._tool_choice_observed = False

    @property
    def turn_logs(self) -> List[Dict[str, Any]]:
        """Read-only view for tests/debugging; production uses finalize_and_get_turn_logs."""
        return self._turn_logs

    def _record_turn_event(self) -> None:
        now = time.time()
        if self._turn_started_at is None:
            self._turn_started_at = now
        self._turn_last_event_at = now

    def collect_client_event(self, message: Union[str, dict, Any]) -> None:
        event_obj = _as_dict(message)
        if event_obj is None:
            return

        event_type = event_obj.get("type")
        if event_type == "conversation.item.create":
            item = event_obj.get("item")
            if not isinstance(item, dict):
                return
            if item.get("type") == "function_call_output":
                call_id = item.get("call_id", "")
                if call_id:
                    self._record_turn_event()
                    self._pending_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": item.get("output"),
                        }
                    )
            elif item.get("role") == "user":
                content_list = item.get("content", [])
                if not isinstance(content_list, list):
                    return
                for content in content_list:
                    if isinstance(content, dict) and content.get("type") == "input_text":
                        text = content.get("text", "")
                        if text:
                            self._record_turn_event()
                            self._pending_messages.append({"role": "user", "content": text})
        elif event_type == "session.update":
            session = event_obj.get("session")
            if isinstance(session, dict):
                self._collect_session_config(session)

    def collect_backend_event(self, event_obj: Union[dict, Any]) -> None:
        event = _as_dict(event_obj)
        if event is None:
            return

        event_type = event.get("type")
        if event_type in ("session.created", "session.updated"):
            session = event.get("session")
            if isinstance(session, dict):
                self._collect_session_config(session)
            return
        if event_type == "conversation.item.input_audio_transcription.completed":
            self._record_turn_event()
            self._pending_results.append(event)
            transcript = event.get("transcript", "")
            if isinstance(transcript, str) and transcript:
                self._pending_messages.append({"role": "user", "content": transcript})
            return
        if event_type == "response.done":
            self._record_turn_event()
            self._pending_results.append(event)
            self._handle_response_done(event)

    def flush_pending_turn(self) -> None:
        if self._pending_messages or self._pending_results:
            self._finalize_turn(final_response={}, response_id=None, turn_complete=False)

    def finalize_and_get_turn_logs(self) -> List[Dict[str, Any]]:
        self.flush_pending_turn()
        return self._turn_logs

    def _collect_session_config(self, session: Dict[str, Any]) -> None:
        if "instructions" in session:
            instructions = session.get("instructions")
            self._active_instructions = instructions if isinstance(instructions, str) and instructions else None
        tools = session.get("tools")
        if isinstance(tools, list):
            self.session_tools = tools
            self._tools_observed = True
        if "tool_choice" in session:
            self.session_tool_choice = session.get("tool_choice")
            self._tool_choice_observed = True

    def _handle_response_done(self, event_obj: Dict[str, Any]) -> None:
        response = event_obj.get("response")
        if not isinstance(response, dict):
            return

        output = response.get("output")
        if not isinstance(output, list):
            output = []

        text_parts: List[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            if item.get("type") in (None, "message"):
                text = _realtime_assistant_message_text(item)
                if text:
                    text_parts.append(text)

        content = "".join(text_parts) or None
        tool_calls = _realtime_tool_calls_from_response(response)
        status = response.get("status")
        response_id = response.get("id")
        is_final = not tool_calls and status not in ("cancelled", "failed")

        if is_final:
            final_response: Dict[str, Any] = {
                "finish_reason": status or "completed",
                "content": content,
                "tool_calls": tool_calls or None,
                "function_call": None,
                "reasoning_content": None,
                "thinking_blocks": None,
                "reasoning_items": None,
            }
            self._finalize_turn(
                final_response=final_response,
                response_id=response_id,
                turn_complete=True,
            )
            return

        if content or tool_calls:
            assistant_message: Dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            self._pending_messages.append(assistant_message)

    def _finalize_turn(
        self,
        final_response: Dict[str, Any],
        response_id: Optional[Any],
        turn_complete: bool,
    ) -> None:
        self._turn_index += 1
        messages: List[Dict[str, Any]] = []
        if self._active_instructions:
            messages.append({"role": "system", "content": self._active_instructions})
        messages.extend(self._pending_messages)
        assert self._turn_started_at is not None
        assert self._turn_last_event_at is not None
        started_at = self._turn_started_at
        ended_at = self._turn_last_event_at
        turn_log: Dict[str, Any] = {
            "turn_index": self._turn_index,
            "turn_complete": turn_complete,
            "response_id": str(response_id) if response_id is not None else None,
            "messages": messages,
            "response": final_response,
            "results": list(self._pending_results),
            "turn_started_at": started_at,
            "turn_ended_at": ended_at,
        }
        if self._tools_observed:
            turn_log["tools"] = list(self.session_tools)
        if self._tool_choice_observed:
            turn_log["tool_choice"] = self.session_tool_choice
        self._turn_logs.append(turn_log)
        self._pending_messages = []
        self._pending_results = []
        self._turn_started_at = None
        self._turn_last_event_at = None
