from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from openai.types.responses import Response

from plyllm.client import ToolChoice
from plyllm.message import LLMMessage, LLMToolCall, LLMToolSpec
from plyllm.response import LLMResponse
from plyllm.utils import call_id_of, parse_tool_arguments

# Tools on the clients that speak the Responses API (OpenAI, Grok, Metacentrum): a request is a list of input items, and an answer a list of output items.


def input_items(message: LLMMessage) -> list[dict[str, Any]]:
    # a tool result is a function_call_output item; an answer that came from the API is sent back as its output items (the reasoning with its encrypted
    # content, the text, the calls), because with store=False a function call is rejected, or answered worse, without its reasoning item
    if message.role == "tool":
        if message.tool_call_id is None:
            raise ValueError("a tool message names the call it answers (LLMMessage.tool with a call id)")
        return [{"type": "function_call_output", "call_id": message.tool_call_id, "output": message.content}]
    if message.raw is not None:
        return list(message.raw["items"])
    if message.tool_calls:
        text = [{"role": message.role, "content": message.content}] if message.content else []
        return [*text, *({"type": "function_call", "call_id": call_id_of(call), "name": call.name, "arguments": json.dumps(call.arguments)} for call in message.tool_calls)]
    return [message.to_dict()]


def request_fields(tools: Sequence[LLMToolSpec], tool_choice: ToolChoice, encrypted_reasoning: bool = True) -> dict[str, Any]:
    # strict is off: a strict function needs a closed schema, and a move is a free string. The encrypted reasoning comes back so a stateless request can replay it
    fields: dict[str, Any] = {
        "tools": [{"type": "function", "name": tool.name, "description": tool.description, "parameters": tool.parameters, "strict": False} for tool in tools],
        "tool_choice": tool_choice,
    }
    if encrypted_reasoning:
        fields["include"] = ["reasoning.encrypted_content"]
    return fields


def with_tool_calls(answer: LLMResponse, response: Response) -> LLMResponse:
    # the calls of the answer, and its output items for the replay; the answer itself when the model called nothing. Arguments that are not a JSON object raise ValueError
    calls = tuple(LLMToolCall(item.name, parse_tool_arguments(item.name, item.arguments), item.call_id) for item in response.output if item.type == "function_call")
    if not calls:
        return answer
    return replace(answer, tool_calls=calls, raw={"items": [item.model_dump(mode="json", exclude_none=True) for item in response.output]})
