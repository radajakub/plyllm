from __future__ import annotations

import base64
import hashlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MessageRole = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class LLMImage:
    # an image sent inline with a user message: its bytes and their media type (image/png, image/jpeg, ...)
    data: bytes
    media_type: str

    @staticmethod
    def from_path(path: str | Path) -> LLMImage:
        media_type, _ = mimetypes.guess_type(str(path))
        if media_type is None or not media_type.startswith("image/"):
            raise ValueError(f"{path} is not an image file by its extension")
        return LLMImage(Path(path).read_bytes(), media_type)

    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{base64.b64encode(self.data).decode('ascii')}"

    def digest(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True)
class LLMToolSpec:
    # a tool the model may call: its name, what it does and its arguments as a JSON schema (an object with properties)
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class LLMToolCall:
    # a call the model made: the tool's name and its arguments as the model wrote them (not checked against the schema); id is None for a provider that gives none
    name: str
    arguments: dict[str, Any]
    id: str | None = None


@dataclass(frozen=True)
class LLMMessage:
    role: MessageRole
    content: str
    # images go only to a model whose registry entry has vision=True, and only in user messages; LLMClient refuses the rest before sending
    images: tuple[LLMImage, ...] = ()
    # an assistant message that called tools; its content is the text written before the calls
    tool_calls: tuple[LLMToolCall, ...] = ()
    # a tool message answers the call of this name (and id): content is the result
    tool_name: str | None = None
    tool_call_id: str | None = None
    # the provider's own form of an assistant message (LLMResponse.raw), JSON-serializable: sent back instead of content and tool_calls, because a provider may
    # need parts the text lacks (Gemini 3 rejects a replayed function call without its thought signature). None for a message that was written, not received
    raw: dict[str, Any] | None = None

    @staticmethod
    def system(content: str) -> LLMMessage:
        return LLMMessage("system", content)

    @staticmethod
    def user(content: str, images: tuple[LLMImage, ...] = ()) -> LLMMessage:
        return LLMMessage("user", content, images)

    @staticmethod
    def assistant(content: str, tool_calls: tuple[LLMToolCall, ...] = (), raw: dict[str, Any] | None = None) -> LLMMessage:
        return LLMMessage("assistant", content, tool_calls=tool_calls, raw=raw)

    @staticmethod
    def tool(name: str, content: str, call_id: str | None = None) -> LLMMessage:
        return LLMMessage("tool", content, tool_name=name, tool_call_id=call_id)

    def to_dict(self) -> dict[str, str]:
        # text only: a provider that takes images formats them itself, since the APIs differ in how
        if self.images:
            raise ValueError("a message with images has no text-only form; the provider must format its images")
        if self.role == "tool" or self.tool_calls or self.raw is not None:
            raise ValueError("a message with tool calls or results has no text-only form; the provider must format them")
        return {"role": self.role, "content": self.content}
