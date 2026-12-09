"""Tools: a model's function calls and their results as messages. Offline: the Gemini SDK call is replaced, so nothing is sent."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from google.genai.types import Candidate, Content, FinishReason, FunctionCall, FunctionCallingConfigMode, GenerateContentResponse, GenerateContentResponseUsageMetadata, Part
from pydantic import BaseModel

from plyllm import (
    LLM,
    GeminiProviderConfig,
    LLMCallOptions,
    LLMConfig,
    LLMMessage,
    LLMToolCall,
    LLMToolSpec,
    MistralProviderConfig,
    Provider,
)

_MOVE = LLMToolSpec("move", "play a move", {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]})
_SIGNATURE = b"\x00sig\xff"


class _Answer(BaseModel):
    answer: int


def _llm() -> LLM:
    return LLM(LLMConfig(mistral=MistralProviderConfig(api_key="test"), gemini=GeminiProviderConfig(api_key="test")))


def _gemini_answer() -> GenerateContentResponse:
    # what Gemini 3 returns for a move: a thought summary, some text, then the call, whose part carries the thought signature
    parts = [
        Part(text="Centre is best.", thought=True),
        Part(text="I take the centre."),
        Part(function_call=FunctionCall(name="move", args={"action": "5"}, id="call-1"), thought_signature=_SIGNATURE),
    ]
    usage = GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=4, thoughts_token_count=3)
    return GenerateContentResponse(candidates=[Candidate(content=Content(role="model", parts=parts), finish_reason=FinishReason.STOP)], usage_metadata=usage)


def _gemini(monkeypatch: pytest.MonkeyPatch, response: GenerateContentResponse) -> tuple[Any, list[dict[str, Any]]]:
    client = _llm()._provider_map[Provider.GEMINI]
    sent: list[dict[str, Any]] = []

    async def send(kwargs: dict[str, Any]) -> GenerateContentResponse:
        sent.append(kwargs)
        return response

    monkeypatch.setattr(client, "_send", send)
    return client, sent


def _generate(client: Any, messages: list[LLMMessage], **kwargs: Any):
    model = next(model for model in client.get_available_models() if not model.retired and model.model_name == "gemini-3.5-flash-lite")
    return asyncio.run(client.generate(model.model_name, LLMMessage.system("rules"), messages, LLMCallOptions(thinking_enabled=True), **kwargs))


def test_a_function_call_is_read_into_tool_calls_with_the_text_before_it(monkeypatch: pytest.MonkeyPatch):
    client, _ = _gemini(monkeypatch, _gemini_answer())
    response = _generate(client, [LLMMessage.user("your move")], tools=[_MOVE])
    assert response.tool_calls == (LLMToolCall("move", {"action": "5"}, "call-1"),)
    assert response.output_text == "I take the centre."
    assert response.reasoning == ["Centre is best."]
    assert response.finish_reason == "STOP"
    assert response.tokens.input_tokens == 10 and response.tokens.reasoning_tokens == 3


def test_the_raw_answer_keeps_the_thought_signature_and_is_sent_back_whole(monkeypatch: pytest.MonkeyPatch):
    client, sent = _gemini(monkeypatch, _gemini_answer())
    first = _generate(client, [LLMMessage.user("your move")], tools=[_MOVE])
    assert first.raw is not None
    history = [LLMMessage.user("your move"), LLMMessage.assistant(first.output_text, first.tool_calls, first.raw), LLMMessage.tool("move", "the opponent played 1", "call-1")]
    _generate(client, history, tools=[_MOVE])

    contents = sent[-1]["contents"]
    assert [content.role for content in contents] == ["user", "model", "user"]
    # the call part was replayed with its signature, and the thought part with it
    assert [part.thought for part in contents[1].parts] == [True, None, None]
    assert contents[1].parts[2].function_call.name == "move"
    assert contents[1].parts[2].thought_signature == _SIGNATURE
    # the result answers the call by name and id
    result = contents[2].parts[0].function_response
    assert (result.name, result.id, result.response) == ("move", "call-1", {"result": "the opponent played 1"})


def test_a_written_assistant_message_is_sent_as_text_then_calls(monkeypatch: pytest.MonkeyPatch):
    client, sent = _gemini(monkeypatch, _gemini_answer())
    history = [LLMMessage.user("go"), LLMMessage.assistant("thinking", (LLMToolCall("move", {"action": "1"}),)), LLMMessage.tool("move", "ok")]
    _generate(client, history, tools=[_MOVE])
    parts = sent[-1]["contents"][1].parts
    assert parts[0].text == "thinking" and parts[1].function_call.args == {"action": "1"}


@pytest.mark.parametrize(("choice", "mode"), [("auto", FunctionCallingConfigMode.AUTO), ("required", FunctionCallingConfigMode.ANY), ("none", FunctionCallingConfigMode.NONE)])
def test_the_tools_and_the_choice_go_into_the_config_and_the_sdk_never_runs_them(monkeypatch: pytest.MonkeyPatch, choice: Any, mode: FunctionCallingConfigMode):
    client, sent = _gemini(monkeypatch, _gemini_answer())
    _generate(client, [LLMMessage.user("go")], tools=[_MOVE], tool_choice=choice)
    config = sent[-1]["config"]
    declaration = config.tools[0].function_declarations[0]
    assert (declaration.name, declaration.description, declaration.parameters_json_schema) == ("move", "play a move", _MOVE.parameters)
    assert config.tool_config.function_calling_config.mode == mode
    assert config.automatic_function_calling.disable is True


def test_a_text_answer_without_tools_is_unchanged(monkeypatch: pytest.MonkeyPatch):
    answer = GenerateContentResponse(candidates=[Candidate(content=Content(role="model", parts=[Part(text="e4")]), finish_reason=FinishReason.STOP)])
    client, sent = _gemini(monkeypatch, answer)
    response = _generate(client, [LLMMessage.user("go")])
    assert (response.output_text, response.tool_calls, response.raw) == ("e4", (), None)
    config = sent[-1]["config"]
    assert config.tools is None and config.tool_config is None and config.automatic_function_calling is None
    assert sent[-1]["contents"][0].parts[0].text == "go"


def test_a_text_answer_to_a_request_with_tools_has_no_calls(monkeypatch: pytest.MonkeyPatch):
    answer = GenerateContentResponse(candidates=[Candidate(content=Content(role="model", parts=[Part(text="I will think more")]), finish_reason=FinishReason.STOP)])
    client, _ = _gemini(monkeypatch, answer)
    response = _generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    assert (response.output_text, response.tool_calls, response.raw) == ("I will think more", (), None)


def test_the_raw_answer_survives_json(monkeypatch: pytest.MonkeyPatch):
    # a transcript is stored as JSON, so the bytes of the signature must come back from it
    import json

    client, sent = _gemini(monkeypatch, _gemini_answer())
    first = _generate(client, [LLMMessage.user("go")], tools=[_MOVE])
    stored = json.loads(json.dumps(first.raw))
    _generate(client, [LLMMessage.user("go"), LLMMessage.assistant("", first.tool_calls, stored), LLMMessage.tool("move", "ok", "call-1")], tools=[_MOVE])
    assert sent[-1]["contents"][1].parts[2].thought_signature == _SIGNATURE


def test_a_provider_without_tools_refuses_them_before_sending(monkeypatch: pytest.MonkeyPatch):
    # every generation client takes tools now, so one is made to look like a client that does not
    client = _llm()._provider_map[Provider.MISTRAL]
    monkeypatch.setattr(client, "supports_tools", False)
    model = next(model for model in client.get_available_models() if not model.retired)
    with pytest.raises(NotImplementedError, match="mistral"):
        asyncio.run(client.generate(model.model_name, LLMMessage.system("rules"), [LLMMessage.user("go")], LLMCallOptions(), tools=[_MOVE]))
    with pytest.raises(NotImplementedError, match="mistral"):
        asyncio.run(client.generate(model.model_name, LLMMessage.system("rules"), [LLMMessage.user("go"), LLMMessage.tool("move", "ok")], LLMCallOptions()))


def test_tools_with_a_schema_or_with_repeated_names_are_refused(monkeypatch: pytest.MonkeyPatch):
    client, _ = _gemini(monkeypatch, _gemini_answer())
    with pytest.raises(ValueError, match="structured"):
        _generate(client, [LLMMessage.user("go")], tools=[_MOVE], output_schema=_Answer)
    with pytest.raises(ValueError, match="unique"):
        _generate(client, [LLMMessage.user("go")], tools=[_MOVE, _MOVE])


def test_a_tool_message_without_a_name_is_refused(monkeypatch: pytest.MonkeyPatch):
    client, _ = _gemini(monkeypatch, _gemini_answer())
    with pytest.raises(ValueError, match="names the tool"):
        _generate(client, [LLMMessage.user("go"), LLMMessage("tool", "ok")], tools=[_MOVE])


def test_a_message_with_tools_has_no_text_only_form():
    assert LLMMessage.user("go").to_dict() == {"role": "user", "content": "go"}
    for message in (LLMMessage.tool("move", "ok"), LLMMessage.assistant("", (LLMToolCall("move", {}),)), LLMMessage.assistant("", raw={"parts": []})):
        with pytest.raises(ValueError, match="tool"):
            message.to_dict()


def test_the_results_of_parallel_calls_are_one_user_turn(monkeypatch: pytest.MonkeyPatch):
    client, sent = _gemini(monkeypatch, _gemini_answer())
    calls = (LLMToolCall("move", {"action": "1"}, "a"), LLMToolCall("move", {"action": "2"}, "b"))
    history = [LLMMessage.user("go"), LLMMessage.assistant("", calls), LLMMessage.tool("move", "first", "a"), LLMMessage.tool("move", "ignored", "b"), LLMMessage.user("again")]
    _generate(client, history, tools=[_MOVE])
    contents = sent[-1]["contents"]
    assert [content.role for content in contents] == ["user", "model", "user", "user"]
    assert [part.function_response.id for part in contents[2].parts] == ["a", "b"]
