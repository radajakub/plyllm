"""Tools on the Chat Completions clients (vLLM, Ollama): the body they send and how they read the calls a server returns. A fake SDK stands in for the server."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from plyllm import FailureKind, LLMCallError, LLMCallOptions, LLMMessage, LLMToolCall, LLMToolSpec
from plyllm.providers.ollama.client import OllamaLLMClient
from plyllm.providers.vllm.client import VllmLLMClient

_MOVE = LLMToolSpec("move", "play a move", {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]})


class _FakeCompletions:
    def __init__(self, response: ChatCompletion) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> ChatCompletion:
        self.kwargs = kwargs
        return self.response


def _completion(content: str | None = None, calls: list[tuple[str, str, str]] | None = None, reasoning: str | None = None) -> ChatCompletion:
    # what vLLM returns for a message that called tools: content may be null, each call has an id and its arguments as a JSON string
    message: dict[str, Any] = {"role": "assistant", "content": content, "refusal": None}
    if calls:
        message["tool_calls"] = [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}} for call_id, name, arguments in calls]
    if reasoning:
        message["reasoning"] = reasoning
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "qwen-3.8-27b-fp8",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": message}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
    )


def _client(response: ChatCompletion) -> tuple[VllmLLMClient, _FakeCompletions]:
    completions = _FakeCompletions(response)
    return VllmLLMClient(cast(AsyncOpenAI, SimpleNamespace(chat=SimpleNamespace(completions=completions)))), completions


def _generate(client: VllmLLMClient, messages: list[LLMMessage], **kwargs: Any):
    return asyncio.run(client.generate("qwen-3.8-27b-fp8", LLMMessage.system("rules"), messages, LLMCallOptions(thinking_enabled=True), **kwargs))


def test_the_tools_and_the_choice_are_sent_as_chat_completions_functions():
    client, completions = _client(_completion("ok"))
    _generate(client, [LLMMessage.user("go")], tools=[_MOVE], tool_choice="required")
    assert completions.kwargs["tools"] == [{"type": "function", "function": {"name": "move", "description": "play a move", "parameters": _MOVE.parameters}}]
    assert completions.kwargs["tool_choice"] == "required"


def test_a_request_without_tools_is_unchanged():
    client, completions = _client(_completion("ok"))
    _generate(client, [LLMMessage.user("go")])
    assert "tools" not in completions.kwargs and "tool_choice" not in completions.kwargs
    assert completions.kwargs["messages"][1] == {"role": "user", "content": "go"}


def test_a_call_is_read_with_its_id_and_arguments_and_the_reasoning_apart():
    client, _ = _client(_completion(None, [("call-1", "move", '{"action": "C2R2"}')], reasoning="the centre"))
    response = _generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    assert response.tool_calls == (LLMToolCall("move", {"action": "C2R2"}, "call-1"),)
    assert response.output_text == "" and response.reasoning == ["the centre"] and response.finish_reason == "tool_calls"
    # the reasoning is kept with the calls for the replay
    assert response.raw == {"reasoning": "the centre"}


def test_a_call_without_reasoning_has_no_raw():
    client, _ = _client(_completion(None, [("call-1", "move", '{"action": "C2R2"}')]))
    assert _generate(client, [LLMMessage.user("go")], tools=[_MOVE]).raw is None


def test_the_reasoning_of_an_earlier_call_is_sent_back_as_the_reasoning_field_unless_raw_is_none():
    client, completions = _client(_completion("ok"))
    call = (LLMToolCall("move", {"action": "1"}, "a"),)
    kept = [LLMMessage.user("go"), LLMMessage.assistant("", call, {"reasoning": "the centre"}), LLMMessage.tool("move", "ok", "a")]
    _generate(client, kept, tools=[_MOVE])
    assert completions.kwargs["messages"][2]["reasoning"] == "the centre"
    dropped = [LLMMessage.user("go"), LLMMessage.assistant("", call, None), LLMMessage.tool("move", "ok", "a")]
    _generate(client, dropped, tools=[_MOVE])
    assert "reasoning" not in completions.kwargs["messages"][2]


def test_the_reasoning_of_an_earlier_answer_without_a_call_is_sent_back_too():
    # a conversation without tools: each answer keeps its reasoning in raw (the caller takes it from the response), and it goes back as the reasoning field
    client, completions = _client(_completion("ok"))
    kept = [LLMMessage.user("go"), LLMMessage.assistant("Action: 1", (), {"reasoning": "the centre"}), LLMMessage.user("again")]
    _generate(client, kept)
    assert completions.kwargs["messages"][2] == {"role": "assistant", "content": "Action: 1", "reasoning": "the centre"}
    for plain in (LLMMessage.assistant("Action: 1"), LLMMessage.assistant("Action: 1", (), {})):
        _generate(client, [LLMMessage.user("go"), plain, LLMMessage.user("again")])
        assert completions.kwargs["messages"][2] == {"role": "assistant", "content": "Action: 1"}


def test_parallel_calls_come_back_in_order():
    client, _ = _client(_completion("both", [("a", "move", '{"action": "1"}'), ("b", "move", '{"action": "2"}')]))
    assert [call.id for call in _generate(client, [LLMMessage.user("go")], tools=[_MOVE]).tool_calls] == ["a", "b"]


def test_the_history_is_sent_as_an_assistant_message_with_tool_calls_and_tool_results():
    client, completions = _client(_completion("ok"))
    history = [
        LLMMessage.user("go"),
        LLMMessage.assistant("", (LLMToolCall("move", {"action": "1"}, "a"), LLMToolCall("move", {"action": "2"}, "b"))),
        LLMMessage.tool("move", "first", "a"),
        LLMMessage.tool("move", "ignored", "b"),
    ]
    _generate(client, history, tools=[_MOVE])
    sent = completions.kwargs["messages"]
    assert sent[2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "move", "arguments": '{"action": "1"}'}},
            {"id": "b", "type": "function", "function": {"name": "move", "arguments": '{"action": "2"}'}},
        ],
    }
    assert sent[3:] == [{"role": "tool", "tool_call_id": "a", "content": "first"}, {"role": "tool", "tool_call_id": "b", "content": "ignored"}]
    assert json.loads(sent[2]["tool_calls"][0]["function"]["arguments"]) == {"action": "1"}


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", '"text"'])
def test_arguments_that_are_not_a_json_object_are_the_models_failure_with_its_answer_kept(arguments: str):
    client, _ = _client(_completion("I will play", [("c", "move", arguments)]))
    with pytest.raises(LLMCallError) as caught:
        _generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    assert caught.value.kind is FailureKind.UNPARSEABLE and caught.value.response is not None and caught.value.response.output_text == "I will play"


def test_a_call_or_a_result_without_an_id_is_refused_before_sending():
    client, completions = _client(_completion("ok"))
    with pytest.raises(ValueError, match="no id"):
        _generate(client, [LLMMessage.user("go"), LLMMessage.assistant("", (LLMToolCall("move", {}),))], tools=[_MOVE])
    with pytest.raises(ValueError, match="call id"):
        _generate(client, [LLMMessage.user("go"), LLMMessage.tool("move", "ok")], tools=[_MOVE])
    assert completions.kwargs == {}


def test_every_generation_client_but_huggingface_takes_tools():
    from plyllm.providers.claude.client import ClaudeLLMClient
    from plyllm.providers.gemini.client import GeminiLLMClient
    from plyllm.providers.grok.client import GrokLLMClient
    from plyllm.providers.metacentrum.client import MetacentrumLLMClient
    from plyllm.providers.mistral.client import MistralLLMClient
    from plyllm.providers.openai.client import OpenAILLMClient

    assert all(
        client.supports_tools
        for client in (VllmLLMClient, OllamaLLMClient, GeminiLLMClient, OpenAILLMClient, ClaudeLLMClient, GrokLLMClient, MetacentrumLLMClient, MistralLLMClient)
    )
