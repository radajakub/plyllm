"""Tools on the OpenAI (Responses API) and Claude (Messages API) clients: the body they send, how the history is replayed and how they read the calls. A fake SDK stands in for the API."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import AsyncAnthropic
from anthropic.types import Message
from openai import AsyncOpenAI
from openai.types.responses import Response

from plyllm import FailureKind, LLMCallError, LLMCallOptions, LLMMessage, LLMToolCall, LLMToolSpec
from plyllm.providers.claude.client import ClaudeLLMClient
from plyllm.providers.openai.client import OpenAILLMClient

_MOVE = LLMToolSpec("move", "play a move", {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]})


class _Fake:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


# --- OpenAI ----------------------------------------------------------------------------------------

_REASONING = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "the centre"}], "encrypted_content": "ENC"}
_CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "move", "arguments": '{"action": "C2R2"}', "status": "completed"}


def _response(output: list[dict[str, Any]]) -> Response:
    return Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-6-luna",
            "status": "completed",
            "parallel_tool_calls": True,
            "tool_choice": "required",
            "tools": [],
            "output": output,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        }
    )


def _openai(output: list[dict[str, Any]]) -> tuple[OpenAILLMClient, _Fake]:
    fake = _Fake(_response(output))
    return OpenAILLMClient(cast(AsyncOpenAI, SimpleNamespace(responses=fake)), concurrency=1), fake


def _openai_generate(client: OpenAILLMClient, messages: list[LLMMessage], **kwargs: Any):
    return asyncio.run(client.generate("gpt-6-luna", LLMMessage.system("rules"), messages, LLMCallOptions(thinking_enabled=True, reasoning_effort="low"), **kwargs))


def test_openai_sends_function_tools_the_choice_and_asks_for_the_encrypted_reasoning():
    client, fake = _openai([_CALL])
    _openai_generate(client, [LLMMessage.user("go")], tools=[_MOVE], tool_choice="required")
    assert fake.kwargs["tools"] == [{"type": "function", "name": "move", "description": "play a move", "parameters": _MOVE.parameters, "strict": False}]
    assert fake.kwargs["tool_choice"] == "required" and fake.kwargs["include"] == ["reasoning.encrypted_content"]
    assert fake.kwargs["store"] is False


def test_openai_request_without_tools_is_unchanged():
    client, fake = _openai([{"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "4", "annotations": []}]}])
    _openai_generate(client, [LLMMessage.user("go")])
    assert not {"tools", "tool_choice", "include"} & fake.kwargs.keys()
    assert fake.kwargs["input"] == [{"role": "user", "content": "go"}]


def test_openai_call_is_read_with_the_reasoning_apart_and_the_output_items_kept_for_the_replay():
    client, _ = _openai([_REASONING, _CALL])
    response = _openai_generate(client, [LLMMessage.user("go")], tools=[_MOVE], tool_choice="required")
    assert response.tool_calls == (LLMToolCall("move", {"action": "C2R2"}, "call_1"),)
    assert response.reasoning == ["the centre"] and response.output_text == ""
    assert response.raw is not None and [item["type"] for item in response.raw["items"]] == ["reasoning", "function_call"]
    assert response.raw["items"][0]["encrypted_content"] == "ENC"


def test_openai_replays_the_output_items_and_answers_each_call_by_its_id():
    client, fake = _openai([_CALL])
    first = _openai_generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    stored = json.loads(json.dumps(first.raw))
    history = [LLMMessage.user("go"), LLMMessage.assistant("", first.tool_calls, stored), LLMMessage.tool("move", "the opponent played 1", "call_1")]
    _openai_generate(client, history, tools=[_MOVE])
    assert fake.kwargs["input"] == [{"role": "user", "content": "go"}, *stored["items"], {"type": "function_call_output", "call_id": "call_1", "output": "the opponent played 1"}]


def test_openai_written_assistant_message_is_sent_as_text_then_function_calls():
    client, fake = _openai([_CALL])
    history = [LLMMessage.user("go"), LLMMessage.assistant("thinking", (LLMToolCall("move", {"action": "1"}, "a"),)), LLMMessage.tool("move", "ok", "a")]
    _openai_generate(client, history, tools=[_MOVE])
    assert fake.kwargs["input"][1:] == [
        {"role": "assistant", "content": "thinking"},
        {"type": "function_call", "call_id": "a", "name": "move", "arguments": '{"action": "1"}'},
        {"type": "function_call_output", "call_id": "a", "output": "ok"},
    ]


def test_openai_arguments_that_are_not_a_json_object_are_the_models_failure():
    client, _ = _openai([{**_CALL, "arguments": "{not json"}])
    with pytest.raises(LLMCallError) as caught:
        _openai_generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    assert caught.value.kind is FailureKind.UNPARSEABLE and caught.value.response is not None


def test_openai_refuses_a_result_or_a_call_without_an_id():
    client, fake = _openai([_CALL])
    with pytest.raises(ValueError, match="call id"):
        _openai_generate(client, [LLMMessage.user("go"), LLMMessage.tool("move", "ok")], tools=[_MOVE])
    with pytest.raises(ValueError, match="no id"):
        _openai_generate(client, [LLMMessage.user("go"), LLMMessage.assistant("", (LLMToolCall("move", {}),))], tools=[_MOVE])
    assert fake.kwargs == {}


# --- Claude ----------------------------------------------------------------------------------------


def _message(content: list[dict[str, Any]], stop_reason: str = "tool_use") -> Message:
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "content": content,
            "usage": {"input_tokens": 100, "output_tokens": 40, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens_details": {"thinking_tokens": 30}},
        }
    )


_THINKING = {"type": "thinking", "thinking": "the centre", "signature": "SIG"}
_TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "move", "input": {"action": "C2R2"}}


def _claude(content: list[dict[str, Any]]) -> tuple[ClaudeLLMClient, _Fake]:
    fake = _Fake(_message(content))
    return ClaudeLLMClient(cast(AsyncAnthropic, SimpleNamespace(messages=fake)), concurrency=1), fake


def _claude_generate(client: ClaudeLLMClient, messages: list[LLMMessage], **kwargs: Any):
    return asyncio.run(client.generate("claude-opus-5", LLMMessage.system("rules"), messages, LLMCallOptions(thinking_enabled=True, reasoning_effort="low"), **kwargs))


@pytest.mark.parametrize(("choice", "api"), [("auto", "auto"), ("required", "any"), ("none", "none")])
def test_claude_sends_tools_with_input_schemas_and_the_choice_the_api_names(choice: Any, api: str):
    client, fake = _claude([_TOOL_USE])
    _claude_generate(client, [LLMMessage.user("go")], tools=[_MOVE], tool_choice=choice)
    assert fake.kwargs["tools"] == [{"name": "move", "description": "play a move", "input_schema": _MOVE.parameters}]
    assert fake.kwargs["tool_choice"] == {"type": api}


def test_claude_request_without_tools_is_unchanged():
    client, fake = _claude([{"type": "text", "text": "4"}])
    _claude_generate(client, [LLMMessage.user("go")])
    assert not {"tools", "tool_choice"} & fake.kwargs.keys()
    assert fake.kwargs["messages"] == [{"role": "user", "content": "go"}]


def test_claude_call_is_read_with_thinking_apart_and_the_blocks_kept_with_their_signature():
    client, _ = _claude([_THINKING, {"type": "text", "text": "I take the centre"}, _TOOL_USE])
    response = _claude_generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    assert response.tool_calls == (LLMToolCall("move", {"action": "C2R2"}, "toolu_1"),)
    assert response.output_text == "I take the centre" and response.reasoning == ["the centre"] and response.finish_reason == "tool_use"
    assert response.raw == {"content": [_THINKING, {"type": "text", "text": "I take the centre"}, _TOOL_USE]}


def test_claude_replays_the_blocks_and_puts_the_results_of_parallel_calls_in_one_user_message():
    client, fake = _claude([_THINKING, _TOOL_USE])
    first = _claude_generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    stored = json.loads(json.dumps(first.raw))
    history = [
        LLMMessage.user("go"),
        LLMMessage.assistant("", first.tool_calls, stored),
        LLMMessage.tool("move", "first", "toolu_1"),
        LLMMessage.tool("move", "ignored", "toolu_2"),
    ]
    _claude_generate(client, history, tools=[_MOVE])
    sent = fake.kwargs["messages"]
    assert sent[1] == {"role": "assistant", "content": stored["content"]} and sent[1]["content"][0]["signature"] == "SIG"
    assert sent[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "first"}, {"type": "tool_result", "tool_use_id": "toolu_2", "content": "ignored"}],
    }
    assert len(sent) == 3


def test_claude_written_assistant_message_is_sent_as_text_and_tool_use_blocks():
    client, fake = _claude([_TOOL_USE])
    history = [LLMMessage.user("go"), LLMMessage.assistant("thinking", (LLMToolCall("move", {"action": "1"}, "a"),)), LLMMessage.tool("move", "ok", "a")]
    _claude_generate(client, history, tools=[_MOVE])
    assert fake.kwargs["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "thinking"}, {"type": "tool_use", "id": "a", "name": "move", "input": {"action": "1"}}],
    }


def test_claude_refuses_a_result_or_a_call_without_an_id():
    client, fake = _claude([_TOOL_USE])
    with pytest.raises(ValueError, match="call id"):
        _claude_generate(client, [LLMMessage.user("go"), LLMMessage.tool("move", "ok")], tools=[_MOVE])
    with pytest.raises(ValueError, match="no id"):
        _claude_generate(client, [LLMMessage.user("go"), LLMMessage.assistant("", (LLMToolCall("move", {}),))], tools=[_MOVE])
    assert fake.kwargs == {}
