"""Tools on the Grok and Metacentrum clients (the Responses API, with OpenAI's) and on Mistral (its own chat format): the body they send and how they read the calls. A fake SDK stands in for the API."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from mistralai.client import Mistral
from mistralai.client.models import AssistantMessage, ChatCompletionChoice, ChatCompletionResponse, FunctionCall, TextChunk, ThinkChunk, ToolCall, UsageInfo
from openai import AsyncOpenAI
from openai.types.responses import Response

from plyllm import FailureKind, LLMCallError, LLMCallOptions, LLMMessage, LLMToolCall, LLMToolSpec
from plyllm.providers.grok.client import GrokLLMClient
from plyllm.providers.metacentrum.client import MetacentrumLLMClient
from plyllm.providers.mistral.client import MistralLLMClient

_MOVE = LLMToolSpec("move", "play a move", {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]})


class _Fake:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response

    complete_async = create


# --- Grok and Metacentrum (the Responses API) --------------------------------------------------------

_REASONING = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "the centre"}], "encrypted_content": "ENC"}
_CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "move", "arguments": '{"action": "C2R2"}', "status": "completed"}


def _response(output: list[dict[str, Any]]) -> Response:
    return Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "m",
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


def _grok(output: list[dict[str, Any]]) -> tuple[GrokLLMClient, _Fake]:
    fake = _Fake(_response(output))
    return GrokLLMClient(cast(AsyncOpenAI, SimpleNamespace(responses=fake)), concurrency=1), fake


def _metacentrum(output: list[dict[str, Any]]) -> tuple[MetacentrumLLMClient, _Fake]:
    fake = _Fake(_response(output))
    return MetacentrumLLMClient(cast(AsyncOpenAI, SimpleNamespace(responses=fake)), concurrency=1), fake


def _generate(client: Any, model: str, messages: list[LLMMessage], **kwargs: Any):
    return asyncio.run(client.generate(model, LLMMessage.system("rules"), messages, LLMCallOptions(thinking_enabled=True), **kwargs))


def test_grok_sends_function_tools_asks_for_the_encrypted_reasoning_and_replays_the_output_items():
    client, fake = _grok([_REASONING, _CALL])
    first = _generate(client, "grok-4.3", [LLMMessage.user("go")], tools=[_MOVE], tool_choice="required")
    assert fake.kwargs["tools"] == [{"type": "function", "name": "move", "description": "play a move", "parameters": _MOVE.parameters, "strict": False}]
    assert fake.kwargs["tool_choice"] == "required" and fake.kwargs["include"] == ["reasoning.encrypted_content"]
    assert first.tool_calls == (LLMToolCall("move", {"action": "C2R2"}, "call_1"),) and first.reasoning == ["the centre"]

    stored = json.loads(json.dumps(first.raw))
    _generate(client, "grok-4.3", [LLMMessage.user("go"), LLMMessage.assistant("", first.tool_calls, stored), LLMMessage.tool("move", "ok", "call_1")], tools=[_MOVE])
    assert fake.kwargs["input"] == [{"role": "user", "content": "go"}, *stored["items"], {"type": "function_call_output", "call_id": "call_1", "output": "ok"}]
    assert stored["items"][0]["encrypted_content"] == "ENC"


def test_grok_request_without_tools_is_unchanged_and_bad_arguments_are_the_models_failure():
    client, fake = _grok([{"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "4", "annotations": []}]}])
    _generate(client, "grok-4.3", [LLMMessage.user("go")])
    assert not {"tools", "tool_choice", "include"} & fake.kwargs.keys() and fake.kwargs["input"] == [{"role": "user", "content": "go"}]
    client, _ = _grok([{**_CALL, "arguments": "[1]"}])
    with pytest.raises(LLMCallError) as caught:
        _generate(client, "grok-4.3", [LLMMessage.user("go")], tools=[_MOVE])
    assert caught.value.kind is FailureKind.UNPARSEABLE


def test_metacentrum_sends_the_tools_without_asking_for_encrypted_reasoning():
    client, fake = _metacentrum([_CALL])
    response = _generate(client, "gpt-oss-120b", [LLMMessage.user("go")], tools=[_MOVE], tool_choice="auto")
    assert fake.kwargs["tool_choice"] == "auto" and "include" not in fake.kwargs and fake.kwargs["tools"][0]["name"] == "move"
    assert response.tool_calls == (LLMToolCall("move", {"action": "C2R2"}, "call_1"),)


# --- Mistral -----------------------------------------------------------------------------------------


def _mistral(message: AssistantMessage) -> tuple[MistralLLMClient, _Fake]:
    response = ChatCompletionResponse(
        id="cmpl-1",
        object="chat.completion",
        model="mistral-small-2603",
        created=0,
        usage=UsageInfo.model_validate({"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}),
        choices=[ChatCompletionChoice(index=0, finish_reason="tool_calls", message=message)],
    )
    fake = _Fake(response)
    return MistralLLMClient(cast(Mistral, SimpleNamespace(chat=fake)), concurrency=1), fake


def _mistral_generate(client: MistralLLMClient, messages: list[LLMMessage], **kwargs: Any):
    return asyncio.run(client.generate("mistral-small-4", LLMMessage.system("rules"), messages, LLMCallOptions(thinking_enabled=True, reasoning_effort="high"), **kwargs))


def _call(arguments: Any = '{"action": "C2R2"}') -> ToolCall:
    return ToolCall(id="D681PevKs", function=FunctionCall(name="move", arguments=arguments))


@pytest.mark.parametrize(("choice", "api"), [("auto", "auto"), ("required", "any"), ("none", "none")])
def test_mistral_sends_nested_function_tools_and_the_choice_the_api_names(choice: Any, api: str):
    client, fake = _mistral(AssistantMessage(content="", tool_calls=[_call()]))
    _mistral_generate(client, [LLMMessage.user("go")], tools=[_MOVE], tool_choice=choice)
    assert fake.kwargs["tools"] == [{"type": "function", "function": {"name": "move", "description": "play a move", "parameters": _MOVE.parameters}}]
    assert fake.kwargs["tool_choice"] == api


def test_mistral_request_without_tools_is_unchanged():
    client, fake = _mistral(AssistantMessage(content="4"))
    _mistral_generate(client, [LLMMessage.user("go")])
    assert not {"tools", "tool_choice"} & fake.kwargs.keys() and fake.kwargs["messages"][1] == {"role": "user", "content": "go"}


@pytest.mark.parametrize("arguments", ['{"action": "C2R2"}', {"action": "C2R2"}])
def test_mistral_call_is_read_whether_the_arguments_are_a_string_or_an_object(arguments: Any):
    client, _ = _mistral(AssistantMessage(content="", tool_calls=[_call(arguments)]))
    response = _mistral_generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    assert response.tool_calls == (LLMToolCall("move", {"action": "C2R2"}, "D681PevKs"),)
    assert response.raw is not None and response.raw["message"]["tool_calls"][0]["id"] == "D681PevKs"


def test_mistral_replays_the_whole_message_with_its_thinking_and_names_the_tool_in_the_result():
    thinking = AssistantMessage(content=[ThinkChunk(thinking=[TextChunk(text="the centre")]), TextChunk(text="I play it")], tool_calls=[_call()])
    client, fake = _mistral(thinking)
    first = _mistral_generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    assert first.reasoning == ["the centre"] and first.output_text == "I play it"
    stored = json.loads(json.dumps(first.raw))
    _mistral_generate(client, [LLMMessage.user("go"), LLMMessage.assistant(first.output_text, first.tool_calls, stored), LLMMessage.tool("move", "ok", "D681PevKs")], tools=[_MOVE])
    sent = fake.kwargs["messages"]
    assert sent[2] == stored["message"] and sent[2]["content"][0]["type"] == "thinking"
    assert sent[3] == {"role": "tool", "name": "move", "content": "ok", "tool_call_id": "D681PevKs"}


def test_mistral_written_assistant_message_and_bad_arguments_and_missing_ids():
    client, fake = _mistral(AssistantMessage(content="", tool_calls=[_call()]))
    history = [LLMMessage.user("go"), LLMMessage.assistant("thinking", (LLMToolCall("move", {"action": "1"}, "a"),)), LLMMessage.tool("move", "ok", "a")]
    _mistral_generate(client, history, tools=[_MOVE])
    assert fake.kwargs["messages"][2] == {
        "role": "assistant",
        "content": "thinking",
        "tool_calls": [{"id": "a", "type": "function", "function": {"name": "move", "arguments": '{"action": "1"}'}}],
    }
    with pytest.raises(ValueError, match="call id"):
        _mistral_generate(client, [LLMMessage.user("go"), LLMMessage.tool("move", "ok")], tools=[_MOVE])
    with pytest.raises(ValueError, match="no id"):
        _mistral_generate(client, [LLMMessage.user("go"), LLMMessage.assistant("", (LLMToolCall("move", {}),))], tools=[_MOVE])
    bad, _ = _mistral(AssistantMessage(content="hm", tool_calls=[_call("{not json")]))
    with pytest.raises(LLMCallError) as caught:
        _mistral_generate(bad, [LLMMessage.user("go")], tools=[_MOVE])
    assert caught.value.kind is FailureKind.UNPARSEABLE and caught.value.response is not None
