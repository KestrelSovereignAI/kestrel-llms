"""Stateless Chat Completions on an Azure AI Foundry deployment."""

from __future__ import annotations

import json
import math
import os
import re
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import aclosing
from dataclasses import fields, is_dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any, AsyncIterator, Awaitable, Callable, cast

import openai
from azure.core.credentials_async import AsyncTokenCredential
from azure.core.exceptions import ClientAuthenticationError
from azure.core.pipeline.transport import AioHttpTransport
from azure.identity.aio import (
    DefaultAzureCredential,
    ManagedIdentityCredential,
    get_bearer_token_provider,
)
from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import ValidationError as SchemaValidationError
from pydantic import BaseModel

from kestrel_llm_openai_compat import (
    STANDARD_COMPLETION_KWARGS,
    completion_kwargs,
    normalize_messages,
    reject_tools_in_text_stream,
    stream_with_tool_calls,
    strict_json_loads,
    strict_json_schema,
    to_llm_response,
)
from kestrel_sdk.llm import (
    LLMAdapter,
    LLMProtocolError,
    LLMResponse,
    ModelInfo,
    ProviderCapabilities,
    ProviderInfo,
    ReasoningControlMode,
    RequestOptions,
    StructuredOutputMode,
    ToolCallStarted,
    ToolStreamingMode,
)

_DEFAULT_ENTRA_AUDIENCE = "https://cognitiveservices.azure.com/.default"
_ENTRA_AUDIENCES = (_DEFAULT_ENTRA_AUDIENCE, "https://ai.azure.com/.default")
_ENDPOINT = re.compile(
    r"https://[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.(?:openai|services\.ai)\.azure\.com/openai/v1/?"
)
# Specialized GPT variants and Responses-only deployments cannot serve this text route.
# https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure
# https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses#supported-models
_NON_CHAT_DEPLOYMENT = re.compile(
    r"gpt-(?:[a-z0-9._-]*-)?(?:image|realtime|audio|transcribe|tts)(?:-|$)"
    r"|(?:gpt-5(?:\.[123])?-codex|gpt-5(?:\.4)?-pro|codex-mini|o3-pro|computer-use-preview)(?:-|$)"
)
_DEPLOYMENT_TYPES = ("Standard", "DataZoneStandard", "GlobalStandard")
_BOOLEAN_CAPABILITIES = ("tools", "streaming", "streaming_tools", "vision", "reasoning_control")
_STRUCTURED_MODES = (
    StructuredOutputMode.NONE, StructuredOutputMode.JSON_OBJECT, StructuredOutputMode.JSON_SCHEMA,
)
_PASSTHROUGH = (
    *(key for key in STANDARD_COMPLETION_KWARGS if key != "extra_body"),
    "reasoning_effort",
    "store",
)
_THINK_TAGS = ("<think>", "</think>")
_THINK_TAG = re.compile(r"</?think>")


class _DeepSeekContent:
    """Classify DeepSeek output at its first non-whitespace character.

    While undecided, buffer leading whitespace and any prefix of `<think>`.
    If a reasoning block starts there, drop the whitespace and the block.
    Otherwise emit the buffered text verbatim. Once the answer begins, emit
    all of its text verbatim, including any later tags.

    A normal `stop` flushes an undecided whitespace-only or tag-prefix
    buffer as literal text. Truncation, other finish reasons, and a missing
    finish reason leave that buffer unreported. An open reasoning block
    remains hidden even on a normal stop.
    """

    def __init__(self) -> None:
        self._depth = 0
        self._pending = ""
        self._reading_answer = False

    def feed(self, text: str) -> str:
        if self._reading_answer:
            return text
        text = self._pending + text
        self._pending = ""
        if not self._depth:
            opening_tag = _THINK_TAGS[0]
            candidate = text.lstrip()
            if not candidate.startswith(opening_tag):
                if opening_tag.startswith(candidate):
                    self._pending = text
                    return ""
                self._reading_answer = True
                return text
            self._depth = 1
            text = candidate[len(opening_tag):]

        start = 0
        for tag in _THINK_TAG.finditer(text):
            if tag[0] == _THINK_TAGS[0]:
                self._depth += 1
            else:
                self._depth -= 1
                if not self._depth:
                    self._reading_answer = True
                    return text[tag.end():]
            start = tag.end()
        tail = text[start:]
        # Pending reasoning text can only affect parsing if it starts a tag.
        offset = tail.rfind("<")
        if offset >= 0 and any(tag.startswith(tail[offset:]) for tag in _THINK_TAGS):
            self._pending = tail[offset:]
        return ""

    def finish(self) -> str:
        tail, self._pending = self._pending, ""
        return "" if self._depth else tail


class _FoundryOpenAI(openai.AsyncOpenAI):
    @property
    def default_headers(self) -> dict[str, str]:
        # The SDK merges ambient OpenAI headers into its defaults. Keep the
        # Foundry defaults independent of that mapping. Bearer auth is separate.
        return {"Accept": "application/json", "Content-Type": "application/json"}


async def _reject_redirect(response: Any) -> None:
    if 300 <= response.status_code < 400:
        raise openai.APIStatusError(
            f"Azure Foundry returned HTTP {response.status_code}; redirects are disabled.",
            response=response, body=None,
        )


class _FoundryClient:
    """Own the OpenAI client and its optional Azure Identity transport."""

    def __init__(
        self, client: openai.AsyncOpenAI, credential: AsyncTokenCredential | None
    ) -> None:
        self._client = client
        self._credential = credential

    @property
    def chat(self):
        return self._client.chat

    async def close(self) -> None:
        try:
            await self._client.close()
        finally:
            if self._credential is not None:
                await self._credential.close()


def _get_api_key(config: dict[str, Any]) -> str | None:
    inline = "api_key" in config
    from_env = "api_key_env" in config
    if inline and from_env:
        raise ValueError("Set only one of api_key and api_key_env for Azure Foundry.")
    if from_env:
        name = config["api_key_env"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Azure Foundry api_key_env must name an environment variable.")
        key = os.environ.get(name)
        if not key or not key.strip():
            raise ValueError(f"Azure Foundry requires a key in {name}.")
        return key
    if inline:
        key = config["api_key"]
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Azure Foundry api_key must be a non-empty key.")
        return key
    return None


def _entra_token_provider(
    credential: AsyncTokenCredential, audience: str,
) -> Callable[[], Awaitable[str]]:
    get_token = get_bearer_token_provider(credential, audience)

    async def token() -> str:
        try:
            value = await get_token()
        except ClientAuthenticationError:
            raise ClientAuthenticationError(
                "Azure Foundry could not acquire a Microsoft Entra token. "
                "Check the configured managed identity or default Azure credentials."
            ) from None
        if not value.strip():
            raise ClientAuthenticationError("Azure Foundry received an empty Microsoft Entra token.")
        return value

    return token


def _managed_identity_credential(client_id: str | None) -> ManagedIdentityCredential:
    if os.environ.get("AZURE_FEDERATED_TOKEN_FILE") and not (
        os.environ.get("IDENTITY_ENDPOINT") or os.environ.get("MSI_ENDPOINT")
    ):
        raise ValueError(
            "Azure Foundry managed_identity found workload identity settings without a platform identity endpoint. "
            "Use the platform identity or configure another credential mode."
        )
    return ManagedIdentityCredential(
        client_id=client_id,
        transport=AioHttpTransport(use_env_settings=False),
        # Azure Identity 1.27.1 otherwise falls back to an ambient workload identity.
        _exclude_workload_identity_credential=True,
    )


def _model_family(config: dict[str, Any]) -> str:
    deployed_model = config.get("deployment_model")
    if isinstance(deployed_model, str):
        model = deployed_model.casefold()
        if _NON_CHAT_DEPLOYMENT.match(model):
            raise ValueError(
                f"Azure Foundry deployment_model {deployed_model!r} is unsupported by the text Chat Completions route."
            )
        if re.fullmatch(r"gpt-[a-z0-9._-]+", model):
            return "gpt"
        if model in {"deepseek-v4-flash", "deepseek-v4-pro"}:
            return "deepseek"
    raise ValueError("Azure Foundry deployment_model must be gpt-*, DeepSeek-V4-Flash, or DeepSeek-V4-Pro.")


def _messages_mention_json(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and "json" in content.casefold():
            return True
        if isinstance(content, (list, tuple)) and any(
            isinstance(part, Mapping)
            and part.get("type") == "text"
            and isinstance(text := part.get("text"), str)
            and "json" in text.casefold()
            for part in content
        ):
            return True
    return False


def _deployment_capabilities(
    config: dict[str, Any], deployment_type: str,
) -> ProviderCapabilities:
    declared = config.get("capabilities", {})
    if not isinstance(declared, dict) or any(
        name != "structured_output" and (name not in _BOOLEAN_CAPABILITIES or type(value) is not bool)
        for name, value in declared.items()
    ):
        raise ValueError("Azure Foundry capabilities require supported names and boolean flags.")
    if declared.get("vision"):
        raise ValueError("Azure Foundry vision requires support for image attachments. Set vision=false.")
    mode = declared.get("structured_output", "none")
    if mode not in _STRUCTURED_MODES:
        raise ValueError("Azure Foundry structured_output must be none, json_object, or json_schema.")
    structured = StructuredOutputMode(mode)
    tools, streaming, streaming_tools, reasoning = (
        declared.get(name, False) for name in ("tools", "streaming", "streaming_tools", "reasoning_control")
    )
    if streaming_tools and not (tools and streaming):
        raise ValueError("Azure Foundry streaming_tools requires both tools and streaming.")
    tool_streaming_mode = ToolStreamingMode.NONE
    if tools and streaming:
        tool_streaming_mode = (
            ToolStreamingMode.NATIVE_DELTA if streaming_tools else ToolStreamingMode.NONSTREAM_FALLBACK
        )
    return ProviderCapabilities(
        supports_tools=tools,
        supports_streaming=streaming,
        supports_structured_output=structured == StructuredOutputMode.JSON_SCHEMA,
        supports_reasoning_control=reasoning,
        structured_output_mode=structured,
        tool_streaming_mode=tool_streaming_mode,
        reasoning_control_mode=ReasoningControlMode.EFFORT if reasoning else ReasoningControlMode.NONE,
        notes=(f"Azure Foundry deployment type: {deployment_type}",),
    )


class AzureFoundryRefusalError(LLMProtocolError):
    """Carry the native refusal separately from the content-free error message."""

    def __init__(self, refusal: str, stop_reason: str | None) -> None:
        super().__init__("Azure Foundry refused to produce a completion.")
        self.refusal = refusal
        self.stop_reason = stop_reason


def _is_schema_integer(_checker: Any, value: Any) -> bool:
    if isinstance(value, Decimal):
        return value == value.to_integral_value()
    return Draft202012Validator.TYPE_CHECKER.is_type(value, "integer")


def _validate_multiple_of(validator, divisor, value, _schema):
    if validator.is_type(value, "number") and value:
        magnitude = value.copy_abs() if isinstance(value, Decimal) else abs(value)
        # A very small exponent can make the exact fraction needlessly large.
        if magnitude < divisor or (Fraction(value) / Fraction(divisor)).denominator != 1:
            yield SchemaValidationError("JSON number is not an exact multiple of the schema value.")


_DecimalSchemaValidator = validators.extend(
    Draft202012Validator,
    validators={"multipleOf": _validate_multiple_of},
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", _is_schema_integer),
)


def _require_finite_floats(model: BaseModel) -> None:
    """Inspect validated field values before accepting the original JSON."""
    pending: list[Any] = [model]
    visited: dict[int, Any] = {}
    while pending:
        value = pending.pop()
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Typed response contains a non-finite float.")
            continue
        identity = id(value)
        if identity in visited:
            continue
        if isinstance(value, BaseModel):
            pending.extend(vars(value).values())
            if value.model_extra:
                pending.extend(value.model_extra.values())
        elif isinstance(value, Mapping):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset, deque, Iterator)):
            pending.extend(value)
        elif is_dataclass(value) and not isinstance(value, type):
            pending.extend(getattr(value, field.name) for field in fields(value))
        else:
            continue
        visited[identity] = value


def _check_terminal_completion(
    result: LLMResponse,
    *,
    tools_requested: bool,
    response_format: type[BaseModel] | None,
    response_schema: dict[str, Any] | None,
) -> None:
    """Decide whether an assembled completion can be returned.

    Finish reason   | Evidence                           | Result
    --------------- | ---------------------------------- | -----------------------
    Any             | Native refusal                     | Raise with refusal
    function_call   | Any                                | Reject legacy evidence
    tool_calls      | Requested and assembled calls      | Return the tool turn
    tool_calls      | Missing or unsolicited calls       | Reject the completion
    Other or absent | Assembled calls                    | Reject the completion
    stop            | Typed answer, no calls or refusal  | Validate schema and model
    Any remaining   | No calls or refusal                | Preserve native finish

    The strict wire assembler rejects legacy `function_call` fields before
    assembly. Refusals and legacy evidence take priority over answer handling.
    """
    raw = result.raw
    refusal = raw.get("refusal") if isinstance(raw, dict) else (
        getattr(raw.choices[0].message, "refusal", None) if raw is not None else None
    )
    if refusal:
        raise AzureFoundryRefusalError(refusal, result.stop_reason)
    if result.stop_reason == "function_call":
        raise LLMProtocolError("Azure Foundry returned an unsupported legacy function_call finish reason.")
    if result.has_tool_calls and not tools_requested:
        raise LLMProtocolError("Azure Foundry returned tool evidence without a tool request.")
    if result.stop_reason == "tool_calls":
        if not result.has_tool_calls:
            raise LLMProtocolError("Azure Foundry returned tool_calls finish evidence without assembled calls.")
        return
    if result.has_tool_calls:
        raise LLMProtocolError("Azure Foundry returned calls without a tool_calls finish reason.")
    if response_format is None or response_schema is None or result.stop_reason != "stop":
        return
    if result.content is None:
        raise LLMProtocolError("Azure Foundry returned no content for a typed response.")
    try:
        decoded = strict_json_loads(result.content, preserve_precision=True)
        wire_schema = strict_json_loads(json.dumps(response_schema, allow_nan=False), preserve_precision=True)
        _DecimalSchemaValidator(wire_schema).validate(decoded)
        validated = response_format.model_validate_json(result.content, strict=True)
        _require_finite_floats(validated)
    except (SchemaValidationError, ValueError, ArithmeticError, RecursionError):
        raise LLMProtocolError("Azure Foundry returned an invalid typed response.") from None


class AzureFoundryAdapter(LLMAdapter):
    provider_name = "azure_foundry"

    def __init__(
        self,
        model: str,
        model_family: str,
        deployment_type: str,
        context_window: int,
        capabilities: ProviderCapabilities,
    ) -> None:
        self.model = model
        self.model_family = model_family
        self.deployment_type = deployment_type
        self.context_window = context_window
        self._capabilities = capabilities

    @classmethod
    def create_provider(cls, config: dict[str, Any]) -> ProviderInfo:
        base_url = config.get("base_url")
        if not isinstance(base_url, str) or not _ENDPOINT.fullmatch(base_url):
            raise ValueError(
                "Azure Foundry base_url must use the resource's openai.azure.com or "
                "services.ai.azure.com HTTPS host and the /openai/v1/ path."
            )
        base_url = base_url.rstrip("/") + "/"
        model = config.get("model")
        if not isinstance(model, str) or not model or model.casefold() == "auto" or model.strip() != model:
            raise ValueError("Azure Foundry model must name a specific deployment.")
        family = _model_family(config)
        deployment_type = config.get("deployment_type")
        if deployment_type not in _DEPLOYMENT_TYPES:
            raise ValueError(
                "Azure Foundry deployment_type must be Standard, DataZoneStandard, or GlobalStandard."
            )

        context_window = config.get("context_window")
        if type(context_window) is not int or context_window <= 0:
            raise ValueError("Azure Foundry context_window must be a positive token count.")
        capabilities = _deployment_capabilities(config, deployment_type)

        audience = config.get("entra_audience", _DEFAULT_ENTRA_AUDIENCE)
        if audience not in _ENTRA_AUDIENCES:
            raise ValueError(
                "Azure Foundry entra_audience must be https://cognitiveservices.azure.com/.default "
                "or https://ai.azure.com/.default."
            )
        entra_credential = config.get("entra_credential")
        if "entra_credential" in config:
            if "api_key" in config or "api_key_env" in config:
                raise ValueError("Configure either entra_credential or an API key for Azure Foundry.")
            if entra_credential not in ("managed_identity", "default_chain"):
                raise ValueError("Azure Foundry entra_credential must be managed_identity or default_chain.")

        credential = None
        client_id = config.get("managed_identity_client_id")
        if client_id is not None and (not isinstance(client_id, str) or not client_id.strip()):
            raise ValueError("Azure Foundry managed_identity_client_id must be a non-empty client ID.")
        if "managed_identity_client_id" in config and entra_credential != "managed_identity":
            raise ValueError("Azure Foundry managed_identity_client_id requires entra_credential=managed_identity.")

        if entra_credential is None:
            api_key = _get_api_key(config)
            if api_key is None:
                raise ValueError(
                    "Azure Foundry requires entra_credential=managed_identity, "
                    "entra_credential=default_chain, or API key mode via api_key or api_key_env."
                )
        else:
            if entra_credential == "managed_identity":
                credential = _managed_identity_credential(client_id)
            else:
                credential = DefaultAzureCredential(exclude_managed_identity_credential=True)
            api_key = _entra_token_provider(credential, audience)

        return ProviderInfo(
            name=f"{cls.provider_name}:api",
            vendor=cls.provider_name,
            route="api",
            client=_FoundryClient(
                _FoundryOpenAI(
                    api_key=api_key, base_url=base_url, max_retries=0,
                    admin_api_key="", organization="", project="", webhook_secret="",
                    http_client=openai.DefaultAsyncHttpxClient(
                        follow_redirects=False, event_hooks={"response": [_reject_redirect]},
                    ),
                ),
                credential,
            ),
            adapter=cls(model, family, deployment_type, context_window, capabilities),
            model=model,
            is_cloud=True,
            is_local=False,
            base_url=base_url,
            capabilities=capabilities,
        )

    def display_name(self) -> str:
        return "Azure AI Foundry"

    def substrate_type(self) -> str:
        return self.model_family

    def provider_capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def contract_features(self) -> frozenset[str]:
        caps = self._capabilities
        if caps.supports_streaming and caps.structured_output_mode == StructuredOutputMode.JSON_SCHEMA:
            return frozenset({"streaming_structured_output"})
        return super().contract_features()

    async def list_models(self, client: _FoundryClient) -> list[ModelInfo]:
        return [ModelInfo(
            id=self.model,
            provider=self.provider_name,
            display_name=self.model,
            supports_tools=self._capabilities.supports_tools,
            supports_streaming=self._capabilities.supports_streaming,
            context_limit=self.context_window,
        )]

    def _content_filters(self) -> dict[str, Callable[..., str]]:
        if self.model_family != "deepseek":
            return {}
        content = _DeepSeekContent()
        return {"content_filter": content.feed, "finalize_content": content.finish}

    def _request_options(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        format: str | None,
        response_format: type[BaseModel] | None,
        kwargs: dict[str, Any],
        *,
        streaming: bool = False,
    ) -> dict[str, Any]:
        if model != self.model:
            raise ValueError("Azure Foundry can only call the deployment configured for this route.")
        if kwargs.get("store") or kwargs.get("extra_body"):
            raise ValueError("Azure Foundry requires stateless Chat Completions without raw body overrides.")
        caps = self._capabilities
        if streaming and not caps.supports_streaming:
            raise NotImplementedError("Streaming is disabled for this Azure Foundry deployment.")
        if not caps.supports_tools and (
            tools or any(msg.get("tool_calls") or msg.get("role") == "tool" for msg in messages)
        ):
            raise ValueError("Tools are disabled for this Azure Foundry deployment.")
        if response_format is not None and caps.structured_output_mode != StructuredOutputMode.JSON_SCHEMA:
            raise ValueError("JSON Schema structured output is disabled for this Azure Foundry deployment.")
        if format == "json" and caps.structured_output_mode == StructuredOutputMode.NONE:
            raise ValueError("JSON object structured output is disabled for this Azure Foundry deployment.")
        if format == "json" and response_format is None and not _messages_mention_json(messages):
            raise ValueError("Azure Foundry requires the messages to mention JSON when using format='json'.")
        if any(
            part.get("type") == "image_url"
            for msg in messages
            if isinstance(msg.get("content"), list)
            for part in msg["content"]
            if isinstance(part, dict)
        ):
            raise ValueError("Vision is disabled for this Azure Foundry deployment.")
        reasoning_effort = kwargs.get("reasoning_effort")
        request_options = kwargs.get("request_options")
        if reasoning_effort is None and isinstance(request_options, RequestOptions):
            reasoning_effort = request_options.reasoning_effort
        if reasoning_effort is not None and not caps.supports_reasoning_control:
            raise ValueError("Reasoning control is disabled for this Azure Foundry deployment.")
        options = {
            key: kwargs[key]
            for key in (*_PASSTHROUGH, "max_tokens")
            if key in kwargs and kwargs[key] is not None
        }
        options["store"] = False
        if reasoning_effort is not None:
            options["reasoning_effort"] = reasoning_effort
        return options

    async def get_response(
        self,
        client: _FoundryClient,
        model: str,
        messages: list[dict[str, Any]],
        format: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        options = self._request_options(
            model, messages, tools, format, response_format, kwargs,
        )
        response_schema = strict_json_schema(response_format) if response_format is not None else None
        response = await client.chat.completions.create(
            model=model,
            messages=normalize_messages(messages),
            **completion_kwargs(
                format, tools, response_format, options, passthrough_keys=_PASSTHROUGH,
                response_schema=response_schema,
            ),
        )
        result = to_llm_response(
            response, strict_tool_calls=True, **self._content_filters(),
        )
        _check_terminal_completion(
            result, tools_requested=bool(tools), response_format=response_format, response_schema=response_schema,
        )
        return result

    async def _stream_completion(
        self,
        client: _FoundryClient,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_format: type[BaseModel] | None,
        kwargs: dict[str, Any],
        *,
        format: str | None,
    ) -> AsyncIterator[str | ToolCallStarted | LLMResponse]:
        options = self._request_options(
            model, messages, tools, format, response_format, kwargs, streaming=True,
        )
        response_schema = strict_json_schema(response_format) if response_format is not None else None
        async with aclosing(stream_with_tool_calls(
            client, model, messages, tools, response_format, passthrough_keys=_PASSTHROUGH,
            request_format=format, strict_tool_calls=True, response_schema=response_schema, capture_refusal=True,
            **self._content_filters(), **options,
        )) as stream:
            async for item in stream:
                if isinstance(item, LLMResponse):
                    _check_terminal_completion(
                        item, tools_requested=bool(tools), response_format=response_format,
                        response_schema=response_schema,
                    )
                elif isinstance(item, ToolCallStarted) and not tools:
                    # Report unsolicited calls at the same terminal check as other paths.
                    continue
                yield item

    async def get_streaming_response(
        self,
        client: _FoundryClient,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: type[BaseModel] | None = None,
        *,
        format: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str | LLMResponse]:
        reject_tools_in_text_stream(tools)
        async with aclosing(self._stream_completion(
            client, model, messages, None, response_format, kwargs, format=format,
        )) as stream:
            async for item in stream:
                yield cast(str | LLMResponse, item)

    async def get_streaming_response_with_tools(
        self,
        client: _FoundryClient,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: type[BaseModel] | None = None,
        *,
        format: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str | ToolCallStarted | LLMResponse]:
        if tools and self._capabilities.tool_streaming_mode == ToolStreamingMode.NONSTREAM_FALLBACK:
            response = await self.get_response(
                client, model, messages, format=format, tools=tools, response_format=response_format, **kwargs,
            )
            if response.tool_calls:
                for index, tool_call in enumerate(response.tool_calls):
                    yield ToolCallStarted(index=index, id=tool_call.id, name=tool_call.name)
            elif response.content:
                yield response.content
            yield response
            return

        async with aclosing(self._stream_completion(
            client, model, messages, tools, response_format, kwargs, format=format,
        )) as stream:
            async for item in stream:
                yield item
