from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

# private: the helper chat.completions.parse() uses to build the strict schema; a test pins it against SDK upgrades
from openai.lib._parsing._completions import type_to_response_format_param
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel

from plyllm.client import ToolChoice
from plyllm.errors import FailureKind, LLMCallError
from plyllm.message import LLMMessage, LLMToolCall, LLMToolSpec
from plyllm.options import LLMCallOptions
from plyllm.providers.openweight.common import OpenWeightClientBase, asks_in_prompt, enforces, json_body, schema_instructions, split_think
from plyllm.providers.openweight.models import OpenWeightLLMModel
from plyllm.response import LLMResponse
from plyllm.tokens import LLMTokens
from plyllm.utils import call_id_of, parse_tool_arguments


def _text_and_reasoning(message: ChatCompletionMessage) -> tuple[str, list[str]]:
    # a server started with a reasoning parser returns the reasoning in its own field. vLLM renamed it from
    # reasoning_content to reasoning, and a server may send both with the same text, so the first one set is read.
    # The SDK keeps fields it does not model as attributes
    parsed = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
    reasoning: list[str] = [parsed] if parsed else []
    # without a parser the <think> block stays inline in the content
    text, inline = split_think(message.content or "")
    if inline:
        reasoning.append(inline)
    return text, reasoning


def _tool_calls(message: ChatCompletionMessage) -> tuple[LLMToolCall, ...]:
    return tuple(
        LLMToolCall(call.function.name, parse_tool_arguments(call.function.name, call.function.arguments), call.id) for call in message.tool_calls or [] if call.type == "function"
    )


def _chat_message(message: LLMMessage) -> dict[str, Any]:
    if message.role == "tool":
        if message.tool_call_id is None:
            raise ValueError("a tool message names the call it answers (LLMMessage.tool with a call id)")
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if message.tool_calls:
        calls = [{"id": call_id_of(call), "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)}} for call in message.tool_calls]
        sent: dict[str, Any] = {"role": "assistant", "content": message.content or None, "tool_calls": calls}
        # the reasoning of the call goes back in the field vLLM reads for interleaved thinking, which it hands to the chat template as reasoning_content; Qwen3.8's template
        # renders it for earlier turns unless preserve_thinking is false. A message without it (raw is None) is sent without, and the model does not see its earlier thoughts
        if message.raw is not None and message.raw.get("reasoning"):
            sent["reasoning"] = message.raw["reasoning"]
        return sent
    if message.role == "assistant" and message.raw is not None:
        # an answer without a call whose reasoning is sent back too, in the same field as above: the reasoning of an earlier turn of a conversation. Raw without reasoning is
        # sent as the plain answer
        sent = {"role": "assistant", "content": message.content}
        if message.raw.get("reasoning"):
            sent["reasoning"] = message.raw["reasoning"]
        return sent
    # a text-only message keeps its plain string content, so requests without images are unchanged. Images go as data URLs before the text, the order
    # of the Qwen3-VL and PaddleOCR-VL examples; a URL rather than a file path, since the server does not share the client's filesystem
    if not message.images:
        return message.to_dict()
    parts: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": image.data_url()}} for image in message.images]
    if message.content:
        parts.append({"type": "text", "text": message.content})
    return {"role": message.role, "content": parts}


def _tokens(usage: CompletionUsage | None) -> LLMTokens:
    if usage is None:
        return LLMTokens()
    # vLLM fills the details only when the server is started with --enable-prompt-tokens-details
    cached = usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else None
    reasoning = usage.completion_tokens_details.reasoning_tokens if usage.completion_tokens_details else None
    return LLMTokens(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens, cached_input_tokens=cached or 0, reasoning_tokens=reasoning or 0)


class OpenWeightLLMClient(OpenWeightClientBase[OpenWeightLLMModel, ChatCompletion]):
    # Chat Completions on a server we run, with the sampling and template switches of our registry. A subclass sets
    # the provider, its registry and build()
    supports_tools = True

    def _request(self, model: OpenWeightLLMModel, system: LLMMessage, messages: list[LLMMessage], options: LLMCallOptions, output_schema: type[BaseModel] | None) -> dict[str, Any]:
        params = model.extract_params(options)
        instructions = schema_instructions(system.content, output_schema) if asks_in_prompt(model.schema_delivery, output_schema) and output_schema else system.content
        if not model.system_prompt and instructions:
            raise ValueError(f"Model {model.model_name} takes no system prompt; pass an empty system message and no output schema delivered in the prompt")
        # a model without a system prompt gets no system message: even an empty one would add a line its template renders
        system_messages = [LLMMessage.system(instructions).to_dict()] if model.system_prompt else []
        kwargs: dict[str, Any] = dict(
            model=model.model_string,
            messages=[*system_messages, *(_chat_message(message) for message in messages)],
            **params,
        )
        if enforces(model.schema_delivery, output_schema) and output_schema is not None:
            # the strict schema chat.completions.parse() would send; the answer is checked by LLMClient._answer
            # rather than inside the SDK, so one that does not fit keeps its raw text and tokens
            kwargs["response_format"] = type_to_response_format_param(output_schema)
        return kwargs

    def _apply_tools(self, kwargs: dict[str, Any], tools: Sequence[LLMToolSpec], tool_choice: ToolChoice) -> None:
        # a server only parses the calls when it was started with --enable-auto-tool-choice and a --tool-call-parser (vLLM); "required" is enforced by constrained decoding
        kwargs["tools"] = [{"type": "function", "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters}} for tool in tools]
        kwargs["tool_choice"] = tool_choice

    def _apply_seed(self, kwargs: dict[str, Any], seed: int) -> bool:
        # Chat Completions takes a per-request seed; whether a server's sampler honours it is the server's, not checked here
        kwargs["seed"] = seed
        return True

    async def _send(self, kwargs: dict[str, Any]) -> ChatCompletion:
        return await self._client.chat.completions.create(**kwargs)

    def _tokens_of(self, response: ChatCompletion) -> int:
        return response.usage.total_tokens if response.usage else 0

    def _finish_reason(self, response: ChatCompletion) -> str | None:
        return response.choices[0].finish_reason if response.choices else None

    def _parse(self, model: OpenWeightLLMModel, response: ChatCompletion, output_schema: type[BaseModel] | None) -> LLMResponse:
        message = response.choices[0].message
        output_text, reasoning = _text_and_reasoning(message)
        if asks_in_prompt(model.schema_delivery, output_schema):
            output_text = json_body(output_text)
        tokens = _tokens(response.usage)

        if message.refusal:
            raise self._refused(model, message.refusal, output_text, reasoning, tokens)

        answer = self._answer(model, output_text, reasoning, tokens, output_schema)
        try:
            calls = _tool_calls(message)
        except ValueError as error:
            raise LLMCallError(FailureKind.UNPARSEABLE, str(error), answer) from error
        if not calls:
            return answer
        # the reasoning stays with the calls, to be sent back as LLMMessage.raw; a caller that wants the message without it sends raw=None
        return replace(answer, tool_calls=calls, raw={"reasoning": "\n".join(reasoning)} if reasoning else None)
