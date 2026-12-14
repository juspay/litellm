"""Behavior pins for ``proxy_server.py`` audio routes.

Pins (PR2):
    - POST /v1/audio/speech
    - POST /audio/speech
    - POST /v1/audio/transcriptions
    - POST /audio/transcriptions
"""

from __future__ import annotations

import asyncio
import io
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import AsyncOpenAI
from starlette.types import Message

import litellm
from litellm.proxy import proxy_server


@pytest.fixture
def patched_speech(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=AsyncMock(),
            post_call_response_headers_hook=AsyncMock(return_value={}),
            update_request_status=AsyncMock(),
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)

    class _FakeBinaryResp:
        async def aiter_bytes(self, chunk_size: int = 8192):
            async def _gen():
                yield b"\x00\x01\x02"

            return _gen()

    async def _llm_call():
        return _FakeBinaryResp()

    async def _fake_route_request(*args, **kwargs):
        return _llm_call()

    monkeypatch.setattr(proxy_server, "route_request", _fake_route_request)
    yield


@pytest.fixture
def patched_speech_error(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=AsyncMock(),
            post_call_response_headers_hook=AsyncMock(return_value={}),
            update_request_status=AsyncMock(),
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)

    async def _raise(*args, **kwargs):
        raise ValueError("speech boom")

    monkeypatch.setattr(proxy_server, "route_request", _raise)
    yield


@pytest.fixture
def patched_transcription(monkeypatch):
    router = MagicMock()
    router.model_names = ["whisper-1"]
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=AsyncMock(),
            post_call_response_headers_hook=AsyncMock(return_value={}),
            update_request_status=AsyncMock(),
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)
    monkeypatch.setattr(
        proxy_server, "check_file_size_under_limit", lambda **kwargs: True
    )

    async def _form_data(request):
        from starlette.datastructures import FormData, UploadFile

        upload = UploadFile(
            filename="audio.mp3",
            file=io.BytesIO(b"\x00\x01\x02"),
        )
        return FormData([("file", upload), ("model", "whisper-1")])

    monkeypatch.setattr(proxy_server, "get_form_data", _form_data)

    async def _llm_call():
        return {"text": "hello world"}

    async def _fake_route_request(*args, **kwargs):
        return _llm_call()

    monkeypatch.setattr(proxy_server, "route_request", _fake_route_request)
    yield


@pytest.fixture
def patched_transcription_error(monkeypatch, patched_transcription):
    async def _raise(*args, **kwargs):
        raise ValueError("transcription boom")

    monkeypatch.setattr(proxy_server, "route_request", _raise)
    yield


@pytest.mark.parametrize("path", ["/v1/audio/speech", "/audio/speech"])
def test_audio_speech_happy_path(client, auth_as, patched_speech, path):
    """Pins ``POST /v1/audio/speech`` and ``POST /audio/speech`` (happy)."""
    payload = {"model": "tts-1", "input": "Hi", "voice": "alloy"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    response_summary = {
        "status_code": response.status_code,
        "content_type": response.headers.get("content-type", ""),
        "body_bytes": response.content,
    }
    assert response_summary == {
        "status_code": 200,
        "content_type": "audio/mpeg",
        "body_bytes": b"\x00\x01\x02",
    }


@pytest.mark.parametrize("path", ["/v1/audio/speech", "/audio/speech"])
def test_audio_speech_error(client, auth_as, patched_speech_error, path):
    """Pins ``POST /v1/audio/speech`` and ``POST /audio/speech`` (error)."""
    payload = {"model": "tts-1", "input": "Hi", "voice": "alloy"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 500
    assert len(response.content) > 0


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"])
def test_audio_transcription_happy_path(client, auth_as, patched_transcription, path):
    """Pins ``POST /v1/audio/transcriptions`` / ``POST /audio/transcriptions`` (happy)."""
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    data = {"model": "whisper-1"}
    with auth_as():
        response = client.post(path, files=files, data=data)
    assert response.status_code == 200
    body = response.json()
    assert body == {"text": "hello world"}
    response_summary = {
        "status_code": response.status_code,
        "text_field": body["text"],
        "media_type_hint": response.headers.get("content-type", "").split(";")[0],
    }
    assert response_summary == {
        "status_code": 200,
        "text_field": "hello world",
        "media_type_hint": "application/json",
    }


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"])
def test_audio_transcription_error(client, auth_as, patched_transcription_error, path):
    """Pins ``POST /v1/audio/transcriptions`` / ``POST /audio/transcriptions`` (error)."""
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    data = {"model": "whisper-1"}
    with auth_as():
        response = client.post(path, files=files, data=data)
    assert response.status_code == 500
    assert len(response.content) > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("disconnect", "language_enabled"), [(False, True), (True, False)])
async def test_speech_relays_first_pcm_before_second_and_closes_provider(
    app, auth_as, patched_speech, monkeypatch, disconnect: bool, language_enabled: bool
):
    release_second = asyncio.Event()
    first_received = asyncio.Event()
    closed = asyncio.Event()

    class DelayedPCM(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"first"
            await release_second.wait()
            yield b"second"

        async def aclose(self):
            closed.set()

    def provider(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["response_format"] == "pcm"
        assert body["speed"] == 1.1
        assert body.get("lang") == ("gu" if language_enabled else None)
        assert "extra_body" not in body
        return httpx.Response(200, headers={"content-type": "audio/pcm"}, stream=DelayedPCM())

    async with AsyncOpenAI(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider))
    ) as sdk:

        async def route_request(*, data, route_type, **kwargs):
            assert route_type == "aspeech"
            model_info = {"tts_languages": {"gu": {"default_voice": "Vaidehi"}}} if language_enabled else {}
            return litellm.aspeech(**data, client=sdk, api_key="test", model_info=model_info)

        monkeypatch.setattr(proxy_server, "route_request", route_request)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/audio/speech",
            "root_path": "",
            "scheme": "http",
            "http_version": "1.1",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "server": ("test", 80),
        }
        request_body = json.dumps(
            {
                "model": "openai/tts-1",
                "input": "hi",
                "voice": "alloy",
                "stream": True,
                "response_format": "pcm",
                "lang": " GU ",
                "speed": 1.1,
            }
        ).encode()
        incoming = asyncio.Queue()
        await incoming.put({"type": "http.request", "body": request_body})
        chunks = []

        async def send(message: Message):
            if message["type"] == "http.response.start":
                assert message["status"] == 200
                assert dict(message["headers"])[b"content-type"] == b"audio/pcm"
            elif message.get("body"):
                chunks.append(message["body"])
                first_received.set()

        with auth_as():
            task = asyncio.create_task(app(scope, incoming.get, send))
            try:
                await asyncio.wait_for(first_received.wait(), timeout=5)
                assert chunks == [b"first"]
                if disconnect:
                    await incoming.put({"type": "http.disconnect"})
                else:
                    release_second.set()
                await asyncio.wait_for(task, timeout=5)
                assert chunks == ([b"first"] if disconnect else [b"first", b"second"])
                assert closed.is_set()
            finally:
                release_second.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
