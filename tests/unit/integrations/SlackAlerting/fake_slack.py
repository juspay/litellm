"""A Slack workspace behind the Web API endpoints the direct-message client calls, answered through respx."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import httpx
import respx

from litellm.integrations.SlackAlerting.slack_direct_message import SLACK_API_BASE

_UPLOAD_URL: Final = "https://files.slack.example/upload/v1/abc"


@dataclass
class FakeSlack:
    """A Slack workspace that knows one user by email and records what reaches each DM channel."""

    users: Mapping[str, str] = field(default_factory=lambda: {"owner@example.com": "U1"})
    failing_methods: frozenset[str] = frozenset()
    texts: list[tuple[str, str]] = field(default_factory=list)  # mutable-ok: the fake records deliveries
    uploads: list[bytes] = field(default_factory=list)  # mutable-ok: the fake records deliveries
    files: list[Mapping[str, object]] = field(default_factory=list)  # mutable-ok: the fake records deliveries
    tokens: set[str] = field(default_factory=set)  # mutable-ok: the fake records deliveries

    def _authorized(self, request: httpx.Request) -> None:
        self.tokens.add(request.headers["Authorization"])

    def _reply(self, method: str, body: Mapping[str, object]) -> httpx.Response:
        if method in self.failing_methods:
            return httpx.Response(
                200, json={"ok": False, "error": "not_allowed", "response_metadata": {"messages": ["missing scope"]}}
            )
        return httpx.Response(200, json={"ok": True, **body})

    def lookup(self, request: httpx.Request) -> httpx.Response:
        self._authorized(request)
        user: Final = self.users.get(request.url.params["email"])
        if user is None:
            return httpx.Response(200, json={"ok": False, "error": "users_not_found"})
        return self._reply("users.lookupByEmail", {"user": {"id": user}})

    def open(self, request: httpx.Request) -> httpx.Response:
        self._authorized(request)
        (user,) = json.loads(request.content)["users"]
        return self._reply("conversations.open", {"channel": {"id": f"D-{user}"}})

    def post(self, request: httpx.Request) -> httpx.Response:
        self._authorized(request)
        body: Final = json.loads(request.content)
        reply: Final = self._reply("chat.postMessage", {})
        if reply.json()["ok"]:
            self.texts.append((body["channel"], body["text"]))
        return reply

    def ticket(self, request: httpx.Request) -> httpx.Response:
        self._authorized(request)
        form: Final = dict(httpx.QueryParams(request.content.decode()))
        return self._reply("files.getUploadURLExternal", {"upload_url": _UPLOAD_URL, "file_id": f"F-{form['length']}"})

    def upload(self, request: httpx.Request) -> httpx.Response:
        self.uploads.append(request.content)
        return httpx.Response(200, text="OK")

    def complete(self, request: httpx.Request) -> httpx.Response:
        self._authorized(request)
        reply: Final = self._reply("files.completeUploadExternal", {})
        if reply.json()["ok"]:
            self.files.append(json.loads(request.content))
        return reply


def install_fake_slack(
    respx_mock: respx.MockRouter,
    users: Mapping[str, str] | None = None,
    failing_methods: frozenset[str] = frozenset(),
) -> FakeSlack:
    fake: Final = (
        FakeSlack(failing_methods=failing_methods)
        if users is None
        else FakeSlack(users=users, failing_methods=failing_methods)
    )
    respx_mock.get(f"{SLACK_API_BASE}/users.lookupByEmail").mock(side_effect=lambda request: fake.lookup(request))
    respx_mock.post(f"{SLACK_API_BASE}/conversations.open").mock(side_effect=lambda request: fake.open(request))
    respx_mock.post(f"{SLACK_API_BASE}/chat.postMessage").mock(side_effect=lambda request: fake.post(request))
    respx_mock.post(f"{SLACK_API_BASE}/files.getUploadURLExternal").mock(
        side_effect=lambda request: fake.ticket(request)
    )
    respx_mock.post(_UPLOAD_URL).mock(side_effect=lambda request: fake.upload(request))
    respx_mock.post(f"{SLACK_API_BASE}/files.completeUploadExternal").mock(
        side_effect=lambda request: fake.complete(request)
    )
    return fake
