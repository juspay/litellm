"""
Direct messages to one Slack user, found by email, through the Slack Web API.

Channel alerts go through incoming webhooks, which cannot address a person. The
service-account flow DMs the requester and the owners instead, so it needs a bot
token: ``SLACK_WEB_API_TOKEN`` or ``SLACK_BOT_TOKEN`` (``xoxb-...``) with the
``users:read``, ``users:read.email``, ``im:write`` and ``chat:write`` scopes, plus
``files:write`` to attach a file. Every failure is logged and reported as False,
because a Slack problem must never fail the request that triggered the message.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

SLACK_API_BASE: Final = "https://slack.com/api"


class _SlackMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    messages: tuple[str, ...] = ()


class _SlackReply(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: bool = False
    error: str | None = None
    response_metadata: _SlackMetadata | None = None

    def failure(self) -> str:
        details: Final = self.response_metadata.messages if self.response_metadata is not None else ()
        return f"{self.error} ({'; '.join(details)})" if details else str(self.error)


class _SlackId(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str


class _LookupReply(_SlackReply):
    user: _SlackId | None = None


class _OpenReply(_SlackReply):
    channel: _SlackId | None = None


class _UploadTicket(_SlackReply):
    upload_url: str | None = None
    file_id: str | None = None


ReplyT = TypeVar("ReplyT", bound=_SlackReply)


def slack_bot_token() -> str | None:
    return os.getenv("SLACK_WEB_API_TOKEN") or os.getenv("SLACK_BOT_TOKEN") or None


@dataclass(frozen=True, slots=True)
class SlackDirectMessenger:
    http: AsyncHTTPHandler
    token: str

    def _auth(self) -> Mapping[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def _json_headers(self) -> Mapping[str, str]:
        return {**self._auth(), "Content-type": "application/json"}

    def _reply(self, method: str, reply_type: type[ReplyT], response_body: bytes) -> ReplyT | None:
        try:
            reply: Final = reply_type.model_validate_json(response_body)
        except ValidationError as error:
            verbose_proxy_logger.warning("Slack %s returned an unreadable reply: %s", method, error)
            return None
        if not reply.ok:
            verbose_proxy_logger.warning("Slack %s failed: %s", method, reply.failure())
            return None
        return reply

    async def _dm_channel(self, user_email: str) -> str | None:
        lookup_response: Final = await self.http.get(
            url=f"{SLACK_API_BASE}/users.lookupByEmail", params={"email": user_email}, headers=self._auth()
        )
        lookup: Final = self._reply("users.lookupByEmail", _LookupReply, lookup_response.content)
        if lookup is None or lookup.user is None:
            return None
        open_response: Final = await self.http.post(
            url=f"{SLACK_API_BASE}/conversations.open", headers=self._json_headers(), json={"users": [lookup.user.id]}
        )
        opened: Final = self._reply("conversations.open", _OpenReply, open_response.content)
        return None if opened is None or opened.channel is None else opened.channel.id

    async def send_text(self, user_email: str, message: str) -> bool:
        """users.lookupByEmail, conversations.open, then chat.postMessage."""
        try:
            channel: Final = await self._dm_channel(user_email)
            if channel is None:
                return False
            posted: Final = await self.http.post(
                url=f"{SLACK_API_BASE}/chat.postMessage",
                headers=self._json_headers(),
                json={"channel": channel, "text": message},
            )
            return self._reply("chat.postMessage", _SlackReply, posted.content) is not None
        except Exception as error:  # noqa: BLE001  # a Slack outage must not fail the request that sent the DM
            verbose_proxy_logger.warning("Slack DM to %s failed: %s", user_email, error)
            return False

    async def send_file(self, user_email: str, message: str, filename: str, content: bytes) -> bool:
        """The external upload flow: open the DM, get an upload URL, send the bytes, then complete the
        upload into the DM channel with `message` as its comment."""
        try:
            channel: Final = await self._dm_channel(user_email)
            if channel is None:
                return False
            ticket_response: Final = await self.http.post(
                url=f"{SLACK_API_BASE}/files.getUploadURLExternal",
                headers=self._auth(),
                data={"filename": filename, "length": str(len(content))},
            )
            ticket: Final = self._reply("files.getUploadURLExternal", _UploadTicket, ticket_response.content)
            if ticket is None or ticket.upload_url is None or ticket.file_id is None:
                return False
            await self.http.post(
                url=ticket.upload_url, headers={"Content-Type": "application/octet-stream"}, content=content
            )
            completed: Final = await self.http.post(
                url=f"{SLACK_API_BASE}/files.completeUploadExternal",
                headers=self._json_headers(),
                json={
                    "files": [{"id": ticket.file_id, "title": filename}],
                    "channel_id": channel,
                    "initial_comment": message,
                },
            )
            return self._reply("files.completeUploadExternal", _SlackReply, completed.content) is not None
        except Exception as error:  # noqa: BLE001  # a Slack outage must not fail the request that sent the DM
            verbose_proxy_logger.warning("Slack file DM to %s failed: %s", user_email, error)
            return False
