# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.10.0] - 2026-12-14

### Changed

- `vllm` and `ollama`: an assistant message that called no tool and is sent with its `raw` now sends the reasoning too (the `reasoning` field), as a message with tool calls already did,
  so a conversation of plain answers can keep the model's earlier thoughts. A message with `raw=None`, or with no reasoning in `raw`, is sent as before.
- OpenAI `gpt-5-mini` and `gpt-5-nano` are marked `retired=True`: OpenAI shut them down on 2026-12-11. Recorded results still load and cost.

## [1.9.0] - 2026-12-09

### Changed

- Tools on the Chat Completions clients (`vllm`, `ollama`): the reasoning of a call that called tools now comes back in `LLMResponse.raw`
  (`{"reasoning": "..."}`) and is sent back as the `reasoning` field of the assistant message when that message is sent with its `raw`, which vLLM hands
  to the chat template as `reasoning_content`. Qwen3.8's template renders it for earlier turns by default, so the model sees its own earlier thoughts.
  Until now (1.8.0) it was left out and `raw` was `None`; a caller that wants a message without it sends `raw=None`.

## [1.8.0] - 2026-12-09

### Added

- Tools in `generate()` (Gemini first; OpenAI, Claude, Grok, Mistral, Metacentrum, vLLM and Ollama in the entries below): `generate(..., tools=[LLMToolSpec(name, description, parameters)], tool_choice="auto" | "required" | "none")`.
  The model's calls come back as `LLMResponse.tool_calls` (`LLMToolCall`), with the text written before them in
  `output_text`. A tool result is `LLMMessage.tool(name, content, call_id)`; an assistant message that called tools is
  `LLMMessage.assistant(text, tool_calls, raw)`. `LLMResponse.raw` is the provider's whole answer as JSON-serializable data
  (for Gemini the content with its thought signatures); send it back as `LLMMessage.raw`, because Gemini 3 rejects a replayed
  function call without its signature. The SDK never runs a function itself. A provider without tool support raises
  `NotImplementedError` before sending; tools cannot be combined with a structured output schema. Requests without tools are
  unchanged. `LLMMessage.to_dict()` raises for a message with tool calls or results.
- Tools on the Chat Completions clients (`vllm`, `ollama`): the same `tools` and `tool_choice`, sent as `function` tools. A call comes
  back with its id and arguments; arguments that are not a JSON object raise `LLMCallError` (`UNPARSEABLE`) with the answer kept. The
  reasoning of an earlier call is not sent back (`LLMResponse.raw` is `None`). A vLLM server parses calls only when started with
  `--enable-auto-tool-choice` and a `--tool-call-parser`.
- Gemini: the results of parallel calls are sent as the parts of one user turn.
- Tools on OpenAI (Responses API): function tools (not strict), `tool_choice`, and `include: reasoning.encrypted_content`, so a stateless request
  (`store=False`) can replay the answer. `LLMResponse.raw` is `{"items": [...]}`, the output items (reasoning, text, calls), sent back whole as
  `LLMMessage.raw`; a result is a `function_call_output` item.
- Tools on Claude (Messages API): `tools` with `input_schema`, and `tool_choice` (`required` is the API's `any`, which some models and thinking modes
  refuse with a 400, and which skips thinking). `LLMResponse.raw` is `{"content": [...]}`, the thinking blocks with their signatures, text and `tool_use`
  blocks, sent back unchanged; the results of one answer's calls are the blocks of one user message.
- `plyllm.utils.parse_tool_arguments` and `call_id_of`, shared by the clients.
- Metacentrum model `kimi-k3.1-pro`, which replaced `kimi-k3` on 2026-11-05 (e-INFRA news), with `kimi-k3`'s settings (not probed). `kimi-k3` is retired, so
  a new call under that name is refused, since the name may now route to the new model; recorded results that name it still resolve.
- Tools on Grok and Metacentrum (the Responses API, with OpenAI's shared code in `plyllm.providers.responses_tools`): Grok asks for the
  encrypted reasoning and replays the output items; Metacentrum sends the tools without asking for it, since whether a hosted model takes tools,
  and replays its reasoning items, is the model's and the e-INFRA server's.
- Tools on Mistral: nested function tools, `tool_choice` (`required` is the API's `any`), a `tool` message with the tool's name and the call id, and the
  whole assistant message (its thinking chunks included) sent back as `LLMMessage.raw`. Arguments may come as a JSON string or an object.

- Images in user messages: `LLMImage` (bytes and media type, `LLMImage.from_path`) and
  `LLMMessage.user(content, images=...)`. Only a model with `vision=True` takes them; every other model raises
  `ValueError` before sending, as does an image in a system or assistant message. The vLLM and Ollama clients send
  them as Chat Completions `image_url` parts with data URLs, before the text; requests without images are unchanged.
  `LLMMessage.to_dict()` raises for a message with images. The batch request hash covers images by their SHA-256 and
  is unchanged for text-only requests.
- vLLM models `qwen-3-vl-30b-a3b-thinking-fp8` (Qwen3-VL-30B-A3B-Thinking, FP8, thinking only) and
  `paddleocr-vl-1.6-bf16` (PaddleOCR-VL-1.6, greedy decoding, no system prompt).
- `OpenWeightLLMModel(system_prompt=False)`: no system message is sent, and a non-empty one is refused.
- `plyllm-generate --image PATH` (repeatable).

## [1.7.0] - 2026-11-12

### Added

- `LLMResponse.finish_reason`: why the provider stopped, as its API names it, also on the response of an
  `LLMCallError` and of a batch request. Responses API (OpenAI, Grok, Metacentrum): `incomplete_details.reason` of an
  incomplete answer (e.g. `max_output_tokens`), else the response `status`; Claude: `stop_reason`; Gemini:
  `finish_reason` of the last continuation hop (e.g. `STOP`, `MAX_TOKENS`); Mistral, vLLM and Ollama (Chat
  Completions): `finish_reason`. `None` for a provider that reports none.
- `LLMResponse.truncated`: the answer was cut at the output limit, whatever the provider calls it.
- `LLMResponse.retries`: the transport retries the call took before its answer arrived (0 for a batch request).
  `safe_call` takes an optional `on_retry` callback.
- A test stub that replaces `LLMClient._send` with an object that is not the provider's SDK response must also replace
  `_finish_reason`.

## [1.6.0] - 2026-11-07

### Added

- Commands `plyllm-models` (the models of every configured provider, `--served` to ask what each serves now) and
  `plyllm-generate` (one call to one model), in `plyllm.cli`. `scripts/models.py` and `scripts/generate.py` still work;
  `scripts/batch.py` and `scripts/decide.py` stay repo-local feature tests.

## [1.5.0] - 2026-11-03

### Added

- A per-call sampling seed: `LLM.generate(..., seed=...)`. It is sent where the provider's API takes one: Gemini
  (`GenerateContentConfig.seed`), Mistral (`random_seed`), and vLLM and Ollama (`seed` in Chat Completions). OpenAI,
  Grok and Metacentrum (Responses API) and Claude take none: the call runs without it, with a `UserWarning` shown once
  per provider and model under Python's default warning filter. `LLMResponse.seed` records
  the seed the request carried, or `None`, also on the response of an `LLMCallError`. The seed is not part of
  `ModelConfig`, so it changes no config string or path, and batch requests carry none.
- A client that overrides `LLMClient.generate` (for example a test stub) must accept the new `seed` parameter.

## [1.4.1] - 2026-10-27

## [1.4.0] - 2026-10-27

### Added

- vLLM: `qwen-3.8-27b-fp8-mtp`, the served name of plyserve's Qwen3.8 FP8 server with MTP speculative decoding.
  Its requests are those of `qwen-3.8-27b-fp8`.

## [1.3.2] - 2026-10-22

### Fixed

- Gemini: a long answer that Gemini splits into several requests (finish reason `CONTINUATION` and a continuation
  token) no longer fails with `AttributeError: __pydantic_generic_metadata__` under a schema. Since google-genai 2.30
  the SDK follows these requests itself and then re-reads the joined answer against the schema, which crashes when
  the schema is a pydantic class (seen with 2.31 on a ~40k-token answer, 2026-10-21). plyllm now turns that off
  (`automatic_continuation=False`) and follows the requests itself, up to 16: the parts are joined in order and the
  tokens are summed, since each request bills the whole prompt again. Batch requests are unchanged and still do not
  follow continuations.

### Changed

- `google-genai>=2.30.0` (was `>=2.14.0`), the first version with `automatic_continuation`.

## [1.3.1] - 2026-10-18

### Changed

- Metacentrum: `qwen-3.8-27b` and `glm-5.3` get the schema in the prompt as well as enforced
  (`PROMPT_AND_ENFORCED`, was `PROMPT`). On our vLLM, the same delivery gave qwen 0 of 1199 unparseable answers and
  no whitespace loop (2026-10-18); on Metacentrum, qwen 2 of 234 (empty answers), against 132 of 361 with the schema
  enforced alone. glm-5.3 is not yet tried. Their requests change, so a judge run on them needs a new revision.
  `gemma-4` stays `PROMPT`.

## [1.3.0] - 2026-10-16

### Added

- Ollama: `qwen-3.8-27b-q8`, the Q8_0 GGUF of Qwen3.8-27B that plyserve serves with its Ollama backend, under the
  same name. Reached with `OLLAMA_BASE_URL` and `OLLAMA_API_KEY` set to plyserve's endpoint and key. Thinking on or
  off only; reasoning levels and the enforced schema with thinking are not yet probed on Ollama.

### Changed

- **Breaking:** `weak_structured_output` is replaced by `schema_delivery: SchemaDelivery` (`ENFORCED`, `PROMPT`,
  `PROMPT_AND_ENFORCED`), and it moves from `LLMModel` to the open-weight models (`OpenWeightLLMModel`,
  `OllamaLLMModel`, `MetacentrumLLMModel`), the only clients that read it. `weak_structured_output=True` is now
  `SchemaDelivery.PROMPT`; the default stays `ENFORCED`. Requests of every Metacentrum, Ollama and gemma entry
  are unchanged.
- vLLM: `qwen-3.8-27b-fp8` gets the schema in the prompt as well as enforced (`PROMPT_AND_ENFORCED`). Enforced
  alone (1.2.3), it sometimes wrote `{"labels": []` and then whitespace until `max_tokens`: under guided decoding
  the model does not see the schema, so it did not know a field was still to come. On trial: a judge run under the
  same cache key reuses earlier answers, so give it a new revision.

### Removed

- `scripts/smoke_vllm.py`, the one-off vLLM smoke test (kept in git history, `c4c5907`).

## [1.2.3] - 2026-10-15

### Changed

- vLLM: `qwen-3.8-27b-fp8` has the output schema enforced by the server (`response_format`) instead of asked
  for in the prompt. In the prompt it lost 1-4% of answers as unparseable on real traces. On trial: a judge run
  under the same cache key as before reuses the in-prompt answers, so give it a new revision. `gemma-4-31b-fp8`
  still asks in the prompt.

## [1.2.2] - 2026-10-15

### Added

- `FailureKind.PROMPT_BLOCKED`: the provider blocked the prompt before the model answered. Gemini raises it
  when `prompt_feedback.block_reason` is set. The same request has been seen blocked once and answered
  another time, so callers can now tell it apart from a refusal and send it again.

### Changed

- Gemini: a blocked prompt is `PROMPT_BLOCKED` instead of `REFUSAL`. An answer stopped by a filter is still
  `REFUSAL`.

## [1.2.1] - 2026-10-15

## [1.2.0] - 2026-10-12

### Added

- `vllm` provider for a vLLM server we run (e.g. through plyserve), configured by `VLLM_BASE_URL` and
  `VLLM_API_KEY`. It uses Chat Completions and sends each model's sampling explicitly. Models:
  `qwen-3.8-27b-fp8`, `gemma-4-31b-fp8`. The `vllm` extra installs the openai SDK.
- `ollama` provider for a local Ollama, through its OpenAI-compatible endpoint, configured by
  `OLLAMA_BASE_URL`. Model: `gemma-4-e4b` (tag `gemma4:e4b`). The `ollama` extra installs the openai SDK.
- `providers/openweight`: `OpenWeightLLMModel` and `OpenWeightLLMClient` for open-weight models on servers we
  run, and `openweight.common` with what every open-weight server client shares (error rules, model listing,
  the schema-in-prompt fallback, `<think>` splitting).

### Changed

- Metacentrum uses `openweight.common` instead of its own copies. Its requests and parsed answers are
  unchanged.

## [1.1.0] - 2026-10-11

### Added

- OpenAI Decisions API: `llm.decide(DecisionModelConfig(Provider.OPENAI, "gpt-6-luna"), text, questions)`
  answers `Predicate`, `Choice` and `Score` questions with probabilities instead of generated text, as a
  `DecisionResponse`. A refused question comes back as a `RefusedAnswer` beside the other answers. Text input
  only. `calculate_decision_cost` bills input tokens only. See the README, "Decisions API".
- Batch API for OpenAI, Claude, Gemini and Mistral: `llm.batch(model, requests, store)` submits new requests,
  collects ended jobs and reports the rest as pending, so a script can be rerun until every answer is in.
  `JsonBatchStore` keeps the running jobs in one JSON file. Requests carry exactly the body `generate` sends
  and their answers are parsed the same way. See the README, "Batch API".
- `LLMResponse.batch` marks an answer from a batch, to be priced with `calculate_cost(..., batch=True)`.
- `FailureKind.EXPIRED` (`batch_expired`) and `FailureKind.CANCELLED` (`batch_cancelled`) for batch
  requests that never ran.

### Changed

- `LLMClient` takes the SDK response type as a second type parameter, and `generate` is now one method in
  the base class built from per-provider `_request`, `_send`, `_tokens_of` and `_parse`. A subclass outside
  this package must implement these instead of `generate`.

- Provider SDKs raised to new majors: `openai>=3.28.0,<4`, `anthropic>=1.13.0,<2`, `mistralai>=3.2.0,<4`.
  All three now use httpx2 instead of httpx.
- Claude no longer accepts `temperature` on any model; a call with one raises `ValueError` before any
  request is sent. anthropic 1.0 removed the argument from `messages.create`. Sonnet 4.6 and Haiku 4.5
  accepted it before.

### Fixed

- Mistral: timeouts and connection failures are retried and classified again. mistralai 3 raises httpx2
  errors, which the client did not catch, so they failed at once as `other`.

## [1.0.0] - 2026-10-10

### Added

- Repository setup: uv project, Makefile, CI (lint, typecheck, tests on Python 3.12 and 3.13, build
  check), and a release script that publishes to PyPI through a GitHub Release.
- The LLM layer of plybench (`plybench.llm`, plybench 2.1.2 plus the unreleased changes up to
  plybench@e27fafc), moved here with its git history: one interface to OpenAI, Gemini, Grok, Claude,
  Mistral, Metacentrum and local HuggingFace embedding models. Import from `plyllm` instead of
  `plybench.llm`; the API is otherwise unchanged. The small helpers it used from plybench
  (`ExtendedEnum`, `MILLION`, `to_bool`, `extract_params`) are copied into `plyllm.utils`.
- `make test-models` (free check that every active model is still served) and `make test-live` (paid
  calls, asks first); `make release` runs `test-models`.
- The prompt cache key sent to OpenAI, Grok and Mistral is configurable: `LLMConfig(prompt_cache_key=...)`,
  `LLMConfig.from_env(prompt_cache_key=...)` or `PROMPT_CACHE_KEY` in the environment. It defaults to
  `PlyLLM`; in plybench it was the fixed string `PlyBench`.
- Provider SDK majors are capped at the versions the live tests ran on (`openai<3`, `anthropic<1`,
  `mistralai<3`, `google-genai<3`).

### Changed

- Metacentrum is configured only through `METACENTRUM_API_KEY` and `METACENTRUM_BASE_URL`. The old
  `OS_API_KEY` / `OS_BASE_URL` fallback is gone; with only those set, Metacentrum is left out.
