from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncOpenAI

# private: the helper responses.parse() uses to build the strict schema; a test pins it against SDK upgrades
from openai.lib._parsing._responses import type_to_text_format_param
from openai.types.responses import Response
from pydantic import BaseModel

from plyllm.client import LLMClient, ToolChoice
from plyllm.errors import FailureKind, LLMCallError, retryable_status, status_kind
from plyllm.llm_config import DEFAULT_PROMPT_CACHE_KEY, LLMConfig
from plyllm.message import LLMMessage, LLMToolSpec
from plyllm.options import LLMCallOptions
from plyllm.providers.grok.models import GrokLLMModel, grok_models
from plyllm.providers.providers import Provider
from plyllm.providers.responses_tools import input_items, request_fields, with_tool_calls
from plyllm.response import LLMResponse
from plyllm.tokens import LLMTokens

# APITimeoutError subclasses APIConnectionError and RateLimitError subclasses APIStatusError, so these two
# cover every failure the SDK raises for a request that was sent
_RETRY_ERRORS = (APIConnectionError, APIStatusError)


def _reasoning_summaries(response: Any) -> list[str]:
    return [summary.text for item in response.output if item.type == "reasoning" for summary in item.summary]


def _refusal(response: Any) -> str | None:
    # a declined request comes back as a refusal content item instead of output text
    refusals = [content.refusal for item in response.output if item.type == "message" for content in item.content if content.type == "refusal"]
    return "\n".join(refusals) if refusals else None


def responses_total_tokens(response: Any) -> int:
    # what the rate gate charges against a tokens_per_minute quota
    usage = response.usage
    if usage is None:
        return 0
    return (usage.input_tokens or 0) + (usage.output_tokens or 0)


def responses_tokens(usage: Any) -> LLMTokens:
    if usage is None:
        return LLMTokens(input_tokens=0, output_tokens=0, cached_input_tokens=0, reasoning_tokens=0)
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return LLMTokens(
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cached_input_tokens=getattr(input_details, "cached_tokens", 0) or 0,
        reasoning_tokens=getattr(output_details, "reasoning_tokens", 0) or 0,
    )


class GrokLLMClient(LLMClient[GrokLLMModel, Response]):
    provider_key = Provider.GROK
    supports_tools = True
    _retry_errors = _RETRY_ERRORS

    def __init__(self, client: AsyncOpenAI, concurrency: int | None = None, prompt_cache_key: str = DEFAULT_PROMPT_CACHE_KEY) -> None:
        super().__init__(grok_models(), [], concurrency)
        self._client = client
        self._prompt_cache_key = prompt_cache_key

    @classmethod
    def build(cls, config: LLMConfig) -> GrokLLMClient | None:
        if config.grok is None:
            return None
        client = AsyncOpenAI(api_key=config.grok.api_key, base_url=config.grok.base_url, timeout=config.grok.timeout)
        return cls(client, config.default_concurrency, config.prompt_cache_key)

    def _should_retry_on_error(self, error: Exception) -> bool:
        if isinstance(error, APIConnectionError):
            return True  # never reached the API, or timed out on the way
        return isinstance(error, APIStatusError) and retryable_status(error.status_code)

    def error_kind(self, error: Exception) -> FailureKind:
        if isinstance(error, APITimeoutError):
            return FailureKind.TIMEOUT  # before APIConnectionError, which it subclasses
        if isinstance(error, APIConnectionError):
            return FailureKind.CONNECTION
        if isinstance(error, APIStatusError):
            return status_kind(error.status_code)
        # e.g. APIResponseValidationError: the API answered, with something the SDK could not read
        return FailureKind.PROVIDER if isinstance(error, APIError) else FailureKind.OTHER

    async def aclose(self) -> None:
        await self._client.close()

    async def served_models(self) -> set[str]:
        return {model.id async for model in self._client.models.list()}

    def _request(self, model: GrokLLMModel, system: LLMMessage, messages: list[LLMMessage], options: LLMCallOptions, output_schema: type[BaseModel] | None) -> dict[str, Any]:
        params = model.extract_params(options)
        kwargs: dict[str, Any] = dict(
            model=model.model_string,
            instructions=system.content,
            input=[item for message in messages for item in input_items(message)],
            store=False,
            prompt_cache_key=self._prompt_cache_key,
            **params,
        )
        if output_schema is not None:
            # the strict schema responses.parse() would send; the answer is checked by LLMClient._answer
            # rather than inside the SDK, so one that does not fit keeps its raw text and tokens
            kwargs["text"] = {"format": type_to_text_format_param(output_schema)}
        return kwargs

    def _apply_tools(self, kwargs: dict[str, Any], tools: Sequence[LLMToolSpec], tool_choice: ToolChoice) -> None:
        kwargs.update(request_fields(tools, tool_choice))

    async def _send(self, kwargs: dict[str, Any]) -> Response:
        return await self._client.responses.create(**kwargs)

    def _tokens_of(self, response: Response) -> int:
        return responses_total_tokens(response)

    def _finish_reason(self, response: Response) -> str | None:
        # the Responses API: why an incomplete answer stopped (e.g. max_output_tokens), else the response status
        details = response.incomplete_details
        return details.reason if response.status == "incomplete" and details is not None and details.reason is not None else response.status

    def _parse(self, model: GrokLLMModel, response: Response, output_schema: type[BaseModel] | None) -> LLMResponse:
        reasoning = _reasoning_summaries(response)
        tokens = responses_tokens(response.usage)

        refusal = _refusal(response)
        if refusal is not None:
            raise self._refused(model, refusal, refusal, reasoning, tokens)

        answer = self._answer(model, response.output_text, reasoning, tokens, output_schema)
        try:
            return with_tool_calls(answer, response)
        except ValueError as error:
            raise LLMCallError(FailureKind.UNPARSEABLE, str(error), answer) from error
