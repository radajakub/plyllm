from __future__ import annotations

import base64
import hashlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MessageRole = Literal["system", "user", "assistant"]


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
class LLMMessage:
    role: MessageRole
    content: str
    # images go only to a model whose registry entry has vision=True, and only in user messages; LLMClient refuses the rest before sending
    images: tuple[LLMImage, ...] = ()

    @staticmethod
    def system(content: str) -> LLMMessage:
        return LLMMessage("system", content)

    @staticmethod
    def user(content: str, images: tuple[LLMImage, ...] = ()) -> LLMMessage:
        return LLMMessage("user", content, images)

    @staticmethod
    def assistant(content: str) -> LLMMessage:
        return LLMMessage("assistant", content)

    def to_dict(self) -> dict[str, str]:
        # text only: a provider that takes images formats them itself, since the APIs differ in how
        if self.images:
            raise ValueError("a message with images has no text-only form; the provider must format its images")
        return {"role": self.role, "content": self.content}
