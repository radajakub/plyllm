"""Checks against the real APIs of every provider configured in .env, at two levels:

- `online` (free, `make test-models`): every active model in the registries is still served.
- `live` (paid, a few cents, `make test-live`, which asks first): a plain and a structured call on the
  cheapest model of each code path.

Both are skipped unless pytest runs with their flag. The unit tests check our logic against hand-built
responses; these check it against the real APIs and the installed SDKs, so run them after changing a
provider or upgrading an SDK. Each provider is skipped when its key is missing. An account without credit
fails the paid calls with a `rate_limit` or `provider_error`.
"""

from __future__ import annotations

import asyncio
import json
import warnings
from collections.abc import Coroutine
from typing import Any, TypeVar, cast

import pytest
from pydantic import BaseModel

from plyllm import (
    LLM,
    Choice,
    ChoiceAnswer,
    ChoiceOption,
    ClaudeProviderConfig,
    DecisionModelConfig,
    GeminiProviderConfig,
    GrokProviderConfig,
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMTokens,
    LLMToolSpec,
    MetacentrumProviderConfig,
    MistralProviderConfig,
    ModelConfig,
    OpenAIProviderConfig,
    Predicate,
    PredicateAnswer,
    Provider,
    ToolChoice,
    VllmProviderConfig,
)

# an account without credit answers 429 (insufficient_quota), which the normal budget would retry for minutes
_LIVE_RETRIES = 2

_SYSTEM = LLMMessage.system("Answer the question.")
_QUESTION = LLMMessage.user("What is 2 + 2? Reply with the number only.")


class _Answer(BaseModel):
    answer: int


# the cheapest model on each code path a provider has; options use the player-config syntax
_MAX_TOKENS = 2048
_OPTIONS = f"thinking_enabled=True,max_tokens={_MAX_TOKENS}"
_EFFORT = "low"
# models that do not accept _EFFORT
_EFFORT_OVERRIDES = {"mistral:mistral-small-4": "high"}
_CASES = [
    "openai:gpt-6-luna",  # reasoning summaries
    "grok:grok-4.3",
    "claude:claude-haiku-4.5",  # numeric thinking budget
    "claude:claude-haiku-5.5",  # effort + adaptive thinking, the path every newer Claude model takes
    "gemini:gemini-3.5-flash-lite",  # thinking_level
    "gemini:gemini-2.5-flash-lite",  # thinking_budget
    "mistral:mistral-small-4",
    "metacentrum:gpt-oss-120b",  # schema enforced by the endpoint
    "metacentrum:gemma-4",  # schema asked for in the prompt
]
# the models for the tool test, one per provider that takes tools (supports_tools); a provider is added here when its client gets tools
_TOOL_CASES = [
    (case, "required")
    for case in ["gemini:gemini-3.5-flash-lite", "openai:gpt-6-luna", "claude:claude-haiku-5.5", "grok:grok-4.3", "mistral:mistral-small-4", "metacentrum:gpt-oss-120b"]
] + [("vllm:qwen-3.8-27b-fp8-tools", "auto"), ("vllm:qwen-3.8-27b-fp8-tools", "required")]  # a vLLM server needs the tool-call parser, and only serves its own model
_MOVE = LLMToolSpec("move", "Play your move in the game.", {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]})
_GAME_SYSTEM = LLMMessage.system("You play tic-tac-toe as X, cells 1-9 row by row. To play, call the `move` tool with the cell number. Do not write the move in text.")
_BOARD = "Board:\n X | . | .\n . | O | .\n . | . | .\nLegal moves: 2 3 4 6 7 8 9. Your move."
# the most one paid call may cost with its output capped at _MAX_TOKENS; keeps expensive models out of _CASES
_MAX_CALL_COST = 0.03
_PROMPT_ALLOWANCE = 1_000  # generous for a one-line question


T = TypeVar("T")


@pytest.fixture
def llm() -> LLM:
    # built per test: the SDKs' connection pools are bound to the event loop that first used them
    llm = LLM(LLMConfig.from_env())
    for client in llm._provider_map.values():
        client._retries = _LIVE_RETRIES
    return llm


def _run(llm: LLM, call: Coroutine[Any, Any, T]) -> T:
    # closes the connection pools on the loop that used them, so nothing is left for the garbage collector
    # to close after the loop is gone ("Event loop is closed")
    async def body() -> T:
        try:
            return await call
        finally:
            await llm.aclose()

    return asyncio.run(body())


def _require(llm: LLM, provider: Provider) -> None:
    if provider not in llm.available_providers:
        pytest.skip(f"{provider.value} is not configured in .env")


# --- offline: runs with the normal suite ---------------------------------------------------------------


@pytest.mark.parametrize("case", _CASES)
def test_no_paid_case_can_cost_more_than_a_few_cents(case: str):
    # catches an expensive model added to _CASES before anyone pays for it; building clients sends nothing
    offline = LLM(
        LLMConfig(
            openai=OpenAIProviderConfig(api_key="offline"),
            grok=GrokProviderConfig(api_key="offline"),
            claude=ClaudeProviderConfig(api_key="offline"),
            gemini=GeminiProviderConfig(api_key="offline"),
            mistral=MistralProviderConfig(api_key="offline"),
            metacentrum=MetacentrumProviderConfig(api_key="offline", base_url="https://offline.invalid/v1"),
        )
    )
    config = ModelConfig.from_string(case)

    worst = offline.calculate_cost(config, LLMTokens(input_tokens=_PROMPT_ALLOWANCE, output_tokens=_MAX_TOKENS))

    assert worst <= _MAX_CALL_COST, f"{case} can cost ${worst:.3f} per call; pick a cheaper model on the same code path"


@pytest.mark.parametrize(("case", "choice"), _TOOL_CASES)
def test_the_tool_cases_are_providers_that_take_tools_and_cost_a_few_cents(case: str, choice: str):
    offline = LLM(
        LLMConfig(
            gemini=GeminiProviderConfig(api_key="offline"),
            openai=OpenAIProviderConfig(api_key="offline"),
            claude=ClaudeProviderConfig(api_key="offline"),
            grok=GrokProviderConfig(api_key="offline"),
            mistral=MistralProviderConfig(api_key="offline"),
            metacentrum=MetacentrumProviderConfig(api_key="offline", base_url="https://offline.invalid/v1"),
            vllm=VllmProviderConfig(api_key="offline", base_url="https://offline.invalid/v1"),
        )
    )
    config = ModelConfig.from_string(case)
    assert offline._provider_map[config.provider].supports_tools
    assert offline.calculate_cost(config, LLMTokens(input_tokens=_PROMPT_ALLOWANCE, output_tokens=_MAX_TOKENS)) <= _MAX_CALL_COST


# --- online, free --------------------------------------------------------------------------------------


@pytest.mark.online
# a vLLM server serves the one model it was started with, so the others in its registry are never all there;
# Ollama is a local server that has to be started by hand
@pytest.mark.parametrize("provider", [provider for provider in Provider if provider not in (Provider.HUGGINGFACE, Provider.VLLM, Provider.OLLAMA)])
def test_every_active_model_is_still_served(llm: LLM, provider: Provider):
    """A model the provider stopped serving fails a run with a 400 that reads like an outage. It is marked
    `retired=True` in its models.py instead of deleted, so recorded results still load and cost."""
    _require(llm, provider)
    models = [*llm.get_available_models(provider), *llm.get_available_embedding_models(provider), *llm.get_available_decision_models(provider)]
    active = {model.model_string for model in models if not model.retired}
    retired = {model.model_string for model in models if model.retired}

    served = _run(llm, llm.served_models(provider))

    revived = retired & served
    if revived:
        warnings.warn(f"{provider.value} serves models marked retired again: {sorted(revived)}", stacklevel=1)
    missing = active - served
    assert not missing, f"{provider.value} no longer serves {sorted(missing)}: mark them retired=True in its models.py"


# --- live, paid ----------------------------------------------------------------------------------------


def _config(case: str) -> ModelConfig:
    return ModelConfig.from_string(f"{case}:{_OPTIONS},reasoning_effort={_EFFORT_OVERRIDES.get(case, _EFFORT)}")


def _check(llm: LLM, config: ModelConfig, response: LLMResponse, live_costs: list[float]) -> None:
    assert response.model_string == llm.resolve_model(config.provider, config.model_name).model_string
    assert response.tokens.input_tokens > 0 and response.tokens.output_tokens > 0, response.tokens
    live_costs.append(llm.calculate_cost(config, response.tokens))


@pytest.mark.live
@pytest.mark.parametrize("case", _CASES)
def test_a_plain_answer(llm: LLM, live_costs: list[float], case: str):
    config = _config(case)
    _require(llm, config.provider)

    response = _run(llm, llm.generate(config, _SYSTEM, [_QUESTION]))

    assert "4" in response.output_text, response.output_text
    _check(llm, config, response, live_costs)


@pytest.mark.live
@pytest.mark.parametrize("case", _CASES)
def test_a_structured_answer(llm: LLM, live_costs: list[float], case: str):
    config = _config(case)
    _require(llm, config.provider)

    response = _run(llm, llm.generate(config, _SYSTEM, [_QUESTION], output_schema=_Answer))

    assert response.resolve_structured_output(_Answer).answer == 4, response.output_text
    _check(llm, config, response, live_costs)


@pytest.mark.live
@pytest.mark.parametrize(("case", "choice"), _TOOL_CASES)
def test_a_tool_call_and_the_replay_of_its_answer_with_a_result(llm: LLM, live_costs: list[float], case: str, choice: str):
    # the second request carries the first answer as the provider gave it (through JSON, as a stored transcript would), which some providers check
    config = _config(case)
    _require(llm, config.provider)

    async def two_steps() -> tuple[LLMResponse, LLMResponse]:
        first = await llm.generate(config, _GAME_SYSTEM, [LLMMessage.user(_BOARD)], tools=[_MOVE], tool_choice=cast(ToolChoice, choice))
        assert first.tool_calls, f"no tool call: {first.output_text!r}"
        call = first.tool_calls[0]
        history = [
            LLMMessage.user(_BOARD),
            LLMMessage.assistant(first.output_text, first.tool_calls, json.loads(json.dumps(first.raw)) if first.raw is not None else None),
            LLMMessage.tool(call.name, "The opponent played 9. Legal moves: 2 3 4 6 7 8. Your move.", call.id),
        ]
        return first, await llm.generate(config, _GAME_SYSTEM, history, tools=[_MOVE], tool_choice=cast(ToolChoice, choice))

    first, second = _run(llm, two_steps())

    for response in (first, second):
        assert [call.name for call in response.tool_calls] == ["move"]
        assert isinstance(response.tool_calls[0].arguments.get("action"), str)
        _check(llm, config, response, live_costs)


@pytest.mark.live
def test_a_decision(llm: LLM, live_costs: list[float]):
    # input tokens only, so this costs a few hundredths of a cent
    config = DecisionModelConfig(Provider.OPENAI, "gpt-6-luna")
    _require(llm, config.provider)
    questions = [
        Predicate("even", "Is the number in the input even?"),
        Choice("parity", "Which parity does the number in the input have?", [ChoiceOption("even"), ChoiceOption("odd")]),
    ]

    # a bare "4" gave a near coin flip on the choice (odd 0.54) while the predicate was right
    response = _run(llm, llm.decide(config, "The number is 4.", questions))

    even, parity = response.answers
    assert isinstance(even, PredicateAnswer) and even.probability > 0.5, even
    assert isinstance(parity, ChoiceAnswer) and parity.choice == "even", parity
    assert response.model_string.startswith(llm.resolve_decision_model(config.provider, config.model_name).model_string), response.model_string
    assert response.tokens.input_tokens > 0, response.tokens
    live_costs.append(llm.calculate_decision_cost(config, response.tokens))
