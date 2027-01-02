"""Shared helpers for OpenAI-compatible Kestrel LLM provider plugins."""

from __future__ import annotations

import json
import math
import re
from contextlib import aclosing
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Type,
    Union,
)

from pydantic import BaseModel

from kestrel_sdk.llm import (
    LLMProtocolError,
    LLMResponse,
    ProviderCapabilities,
    StructuredOutputMode,
    ToolCall,
    ToolCallStarted,
    ToolStreamingMode,
    VisionInputMode,
)

STANDARD_COMPLETION_KWARGS = (
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "extra_body",
)
REASONING_COMPLETION_KWARGS = (*STANDARD_COMPLETION_KWARGS, "reasoning_effort")


def openai_compatible_capabilities(
    *,
    supports_vision: bool = False,
    supports_structured_output: bool = True,
    model_dependent: Sequence[str] = (),
    notes: Sequence[str] = (),
) -> ProviderCapabilities:
    """Return SDK capability metadata for OpenAI-compatible providers.

    Per-model support may still vary by provider/model; use
    ``model_dependent`` to mark those caveats.
    """
    return ProviderCapabilities(
        supports_tools=True,
        supports_streaming=True,
        supports_vision=supports_vision,
        supports_structured_output=supports_structured_output,
        structured_output_mode=StructuredOutputMode.JSON_SCHEMA
        if supports_structured_output
        else StructuredOutputMode.NONE,
        tool_streaming_mode=ToolStreamingMode.NATIVE_DELTA,
        vision_input_mode=VisionInputMode.OPENAI_IMAGE_URL
        if supports_vision
        else VisionInputMode.NONE,
        model_dependent=tuple(model_dependent),
        notes=tuple(notes),
    )


def normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize Chat Completions messages without mutating the caller.

    Kestrel exposes tool-call arguments to downstream code as parsed dicts.
    OpenAI-compatible APIs require assistant ``tool_calls`` history to carry
    ``function.arguments`` as a JSON string on the wire.
    """
    normalized = []
    for msg in messages:
        if "tool_calls" not in msg or not msg["tool_calls"]:
            normalized.append(msg)
            continue

        new_msg = {**msg}
        new_tool_calls = []
        for tool_call in msg["tool_calls"]:
            new_tool_call = {**tool_call}
            function = tool_call.get("function")
            if isinstance(function, dict) and "arguments" in function:
                arguments = function["arguments"]
                if isinstance(arguments, dict):
                    new_tool_call["function"] = {
                        **function,
                        "arguments": json.dumps(arguments),
                    }
            new_tool_calls.append(new_tool_call)
        new_msg["tool_calls"] = new_tool_calls
        normalized.append(new_msg)
    return normalized


MessageNormalizer = Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]
ContentFilter = Callable[[str], str]

# Supported types, schema examples, and Pydantic-generated titles:
# https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/structured-outputs#json-schema-support-and-limitations
_AZURE_STRICT_SCHEMA_KEYWORDS = frozenset({
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "anyOf", "$ref", "$defs", "description", "title",
})
# These annotations do not participate in JSON Schema validation.
_AZURE_STRICT_SCHEMA_OMITTED_ANNOTATIONS = frozenset({
    "default", "examples", "$comment", "deprecated", "readOnly", "writeOnly",
})
# A singleton enum requires exactly the same JSON value as const.
_AZURE_STRICT_SCHEMA_SINGLETON_REWRITES = {"const": "enum"}


def _schema_nodes(
    schema: Any, path: tuple[str | int, ...] = (),
) -> Iterator[tuple[Dict[str, Any], tuple[str | int, ...]]]:
    """Visit subschemas without inspecting field names or annotation values as keywords."""
    if not isinstance(schema, dict):
        return
    yield schema, path
    for key in ("properties", "$defs"):
        children = schema.get(key)
        if isinstance(children, dict):
            for name, child in children.items():
                yield from _schema_nodes(child, (*path, key, name))
    for key in ("items", "additionalProperties"):
        yield from _schema_nodes(schema.get(key), (*path, key))
    branches = schema.get("anyOf")
    if isinstance(branches, list):
        for index, child in enumerate(branches):
            yield from _schema_nodes(child, (*path, "anyOf", index))


def _normalize_strict_schema_node(schema: Dict[str, Any]) -> None:
    """Require every property and close objects in a single schema node."""
    if schema.get("type") == "object":
        if schema.get("additionalProperties", False) is not False:
            raise ValueError("Strict JSON Schema does not support arbitrary object properties.")
        schema["additionalProperties"] = False
        schema["required"] = list(schema.get("properties", {}))


def _schema_location(path: tuple[str | int, ...]) -> str:
    return "$" + "".join(f"[{json.dumps(part)}]" for part in path)


def _normalize_schema_keywords(
    schema: Dict[str, Any], model_name: str, path: tuple[str | int, ...],
) -> None:
    for keyword in _AZURE_STRICT_SCHEMA_OMITTED_ANNOTATIONS:
        schema.pop(keyword, None)
    for source, target in _AZURE_STRICT_SCHEMA_SINGLETON_REWRITES.items():
        if source not in schema:
            continue
        value = schema[source]
        if target in schema:
            # Dropping an existing enum is safe only if it permits the constant.
            existing = schema[target]
            literal = json.dumps(value, sort_keys=True)
            if not isinstance(existing, list) or not any(
                json.dumps(candidate, sort_keys=True) == literal for candidate in existing
            ):
                raise ValueError(
                    f"{model_name} cannot normalize {source!r} alongside {target!r} at {_schema_location(path)}. "
                    "Use a single enum constraint."
                )
        schema[target] = [schema.pop(source)]


def strict_json_schema(response_format: Type[BaseModel]) -> Dict[str, Any]:
    """Build the strict Chat Completions schema with an explicit object root."""
    schema = response_format.model_json_schema()
    ref = schema.get("$ref")
    if "type" not in schema and isinstance(ref, str) and ref.startswith("#/$defs/"):
        # Pydantic puts recursive object models in $defs. Expand the root
        # while keeping that definition available to the child references.
        definition = schema.get("$defs", {}).get(ref.removeprefix("#/$defs/"))
        if isinstance(definition, dict) and definition.get("type") == "object":
            schema = {**definition, **schema}
            del schema["$ref"]
    if schema.get("type") != "object":
        raise ValueError(
            f"{response_format.__name__} has a non-object JSON schema root. "
            "For strict structured output, wrap the response in an object model."
        )
    nodes = list(_schema_nodes(schema))
    for node, path in nodes:
        _normalize_schema_keywords(node, response_format.__name__, path)
        for keyword in node:
            if keyword not in _AZURE_STRICT_SCHEMA_KEYWORDS:
                raise ValueError(
                    f"{response_format.__name__} has unsupported Azure strict JSON Schema "
                    f"keyword {keyword!r} at {_schema_location(path)}. "
                    "Remove the constraint or check it after the reply."
                )
    for node, _ in nodes:
        _normalize_strict_schema_node(node)
    return schema


def _wire_schema_name(name: str) -> str:
    max_length = 64
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    if sanitized == name and 1 <= len(name) <= max_length:
        return name

    # Hash the original so names with a shared sanitized or truncated prefix stay distinct.
    suffix = "_" + sha256(name.encode("utf-8")).hexdigest()[:12]
    prefix = (sanitized or "schema")[:max_length - len(suffix)]
    return prefix + suffix


def completion_kwargs(
    format: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    response_format: Optional[Type[BaseModel]],
    kwargs: Dict[str, Any],
    passthrough_keys: Iterable[str] = STANDARD_COMPLETION_KWARGS,
    *,
    strict_schema: bool = False,
    response_schema: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    extra: Dict[str, Any] = {}
    if response_format is not None and issubclass(response_format, BaseModel):
        if response_schema is not None:
            schema = response_schema
        elif strict_schema:
            schema = strict_json_schema(response_format)
        else:
            schema = response_format.model_json_schema()
            schema["additionalProperties"] = False
        extra["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": _wire_schema_name(response_format.__name__),
                "schema": schema,
                "strict": True,
            },
        }
    elif format == "json":
        extra["response_format"] = {"type": "json_object"}

    if tools:
        extra["tools"] = tools
        extra["tool_choice"] = "auto"

    if "max_tokens" in kwargs:
        extra["max_completion_tokens"] = kwargs["max_tokens"]

    for key in passthrough_keys:
        if key in kwargs:
            extra[key] = kwargs[key]
    return extra


def _single_choice(choices: Any, *, allow_empty: bool = False) -> Any:
    """One selected generation; usage-only stream trailers may have none."""
    if not isinstance(choices, list):
        raise LLMProtocolError("OpenAI completion choices must be a list.")
    if not choices and allow_empty:
        return None
    if len(choices) != 1 or type(getattr(choices[0], "index", None)) is not int or choices[0].index != 0:
        raise LLMProtocolError("OpenAI completion must contain one choice with index zero.")
    return choices[0]


def _native_finish_reason(choice: Any) -> Optional[str]:
    reason = getattr(choice, "finish_reason", None)
    if reason is not None and (type(reason) is not str or not reason):
        raise LLMProtocolError("OpenAI finish_reason must be a non-empty string or null.")
    return reason


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key.")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> Any:
    raise ValueError("Non-JSON numeric constant.")


def _finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Non-finite JSON number.")
    return parsed


def _finite_json_decimal(value: str) -> Decimal:
    # Keep the same finite-range guard without using the rounded result.
    _finite_json_float(value)
    try:
        return Decimal(value)
    except InvalidOperation as error:
        raise ValueError("JSON number cannot be represented as a finite decimal.") from error


def _json_integer_decimal(value: str) -> Decimal:
    # Keep the standard decoder's integer length guard.
    return Decimal(int(value))


def strict_json_loads(text: str, *, preserve_precision: bool = False) -> Any:
    """Decode JSON with unique keys and finite numbers.

    Precision mode retains all numeric tokens as Decimal while preserving
    the default decoder's finite float range and integer length checks.
    """
    return json.loads(
        text, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant,
        parse_float=_finite_json_decimal if preserve_precision else _finite_json_float,
        parse_int=_json_integer_decimal if preserve_precision else int,
    )


def _tool_call(call_id: Any, name: Any, arguments: Any, *, strict: bool = False) -> ToolCall:
    """Decode one complete native call without repairing malformed evidence."""
    if any(type(value) is not str or not value for value in (call_id, name)):
        raise LLMProtocolError("OpenAI tool call requires its native id and name.")
    if strict and (not call_id.strip() or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)):
        raise LLMProtocolError("OpenAI tool call has an invalid native id or function name.")
    if type(arguments) is not str:
        raise LLMProtocolError("OpenAI tool arguments must be a JSON object string.")
    try:
        parsed = strict_json_loads(arguments) if strict else json.loads(arguments)
    except (ValueError, RecursionError) as error:
        raise LLMProtocolError("OpenAI tool arguments must contain valid JSON.") from error
    if not isinstance(parsed, dict):
        raise LLMProtocolError("OpenAI tool arguments must contain a JSON object.")
    return ToolCall(id=call_id, name=name, arguments=parsed)


def _require_unique_tool_ids(tool_calls: list[ToolCall]) -> None:
    if len({call.id for call in tool_calls}) != len(tool_calls):
        raise LLMProtocolError("OpenAI completion returned duplicate tool call ids.")


def to_llm_response(
    response: Any,
    *,
    strict_tool_calls: bool = False,
    content_filter: Optional[ContentFilter] = None,
    finalize_content: Optional[Callable[[], str]] = None,
) -> LLMResponse:
    """Convert a non-streaming SDK response while preserving the raw object.

    Kestrel core knows how to extract provider ``reasoning_content`` from
    ``raw.choices[0].message``. Keep the full response here so callers retain
    provider-specific metadata and usage details.
    """
    choice = _single_choice(getattr(response, "choices", None))
    message = choice.message
    if strict_tool_calls and getattr(message, "function_call", None) is not None:
        raise LLMProtocolError("OpenAI completion returned unsupported legacy function_call evidence.")
    tool_calls = None
    if getattr(message, "tool_calls", None):
        tool_calls = []
        for call in message.tool_calls:
            if strict_tool_calls and getattr(call, "type", None) != "function":
                raise LLMProtocolError("OpenAI tool calls must be function calls.")
            function = getattr(call, "function", None)
            tool_calls.append(_tool_call(
                getattr(call, "id", None), getattr(function, "name", None),
                getattr(function, "arguments", None), strict=strict_tool_calls,
            ))
        if strict_tool_calls:
            _require_unique_tool_ids(tool_calls)

    usage = getattr(response, "usage", None)
    stop_reason = _native_finish_reason(choice)
    content = getattr(message, "content", None)
    if content_filter is not None and isinstance(content, str):
        content = content_filter(content)
        if stop_reason == "stop" and finalize_content is not None:
            content += finalize_content()
        content = content or None
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        raw=response,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        total_tokens=getattr(usage, "total_tokens", None),
        stop_reason=stop_reason,
    )


async def stream_with_tool_calls(
    client: Any,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    response_format: Optional[Type[BaseModel]] = None,
    passthrough_keys: Iterable[str] = STANDARD_COMPLETION_KWARGS,
    message_normalizer: MessageNormalizer = normalize_messages,
    *,
    request_format: Optional[str] = None,
    strict_tool_calls: bool = False,
    content_filter: Optional[ContentFilter] = None,
    finalize_content: Optional[Callable[[], str]] = None,
    strict_schema: bool = False,
    response_schema: Optional[Dict[str, Any]] = None,
    capture_refusal: bool = False,
    **kwargs: Any,
) -> AsyncIterator[Union[str, ToolCallStarted, LLMResponse]]:
    """Stream text and OpenAI-compatible tool calls.

    Kestrel's streaming honesty layer requires a ``ToolCallStarted`` marker
    as soon as a provider begins a tool call. OpenAI-compatible backends expose
    tool calls as indexed deltas, so this helper accumulates each index and
    emits exactly one marker for each call before yielding the final assembled
    ``LLMResponse``.
    """
    extra = completion_kwargs(
        request_format, tools, response_format, kwargs, passthrough_keys=passthrough_keys, strict_schema=strict_schema,
        response_schema=response_schema,
    )
    extra["stream_options"] = {"include_usage": True}
    stream = await client.chat.completions.create(
        model=model, messages=message_normalizer(messages), stream=True, **extra,
    )
    tool_calls: Dict[int, Dict[str, str]] = {}
    text_content = ""
    reasoning_content = ""
    refusal_content = ""
    input_tokens = output_tokens = total_tokens = None
    stop_reason = None

    async with stream:
        async for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                if getattr(usage, "prompt_tokens", None) is not None:
                    input_tokens = usage.prompt_tokens
                if getattr(usage, "completion_tokens", None) is not None:
                    output_tokens = usage.completion_tokens
                if getattr(usage, "total_tokens", None) is not None:
                    total_tokens = usage.total_tokens

            choice = _single_choice(getattr(chunk, "choices", None), allow_empty=True)
            if choice is None:
                continue
            reason = _native_finish_reason(choice)
            delta = choice.delta
            if strict_tool_calls and getattr(delta, "function_call", None) is not None:
                raise LLMProtocolError("OpenAI stream returned unsupported legacy function_call evidence.")
            content = getattr(delta, "content", None)
            reasoning = getattr(delta, "reasoning_content", None)
            refusal = getattr(delta, "refusal", None) if capture_refusal else None
            deltas = getattr(delta, "tool_calls", None) or []
            if stop_reason is not None:
                if content or reasoning or refusal or deltas:
                    raise LLMProtocolError("OpenAI stream returned content after terminal evidence.")
                if reason is not None and reason != stop_reason:
                    raise LLMProtocolError("OpenAI stream returned conflicting terminal reasons.")

            if isinstance(reasoning, str) and reasoning:
                reasoning_content += reasoning
            if isinstance(refusal, str) and refusal:
                refusal_content += refusal
            if isinstance(content, str) and content:
                visible = content_filter(content) if content_filter is not None else content
                if visible:
                    text_content += visible
                    yield visible
            for delta_call in deltas:
                if strict_tool_calls and getattr(delta_call, "type", None) not in (None, "function"):
                    raise LLMProtocolError("OpenAI tool call deltas must be function calls.")
                index = delta_call.index
                if type(index) is not int or index < 0:
                    raise LLMProtocolError("OpenAI tool delta requires a non-negative integer index.")
                is_new = index not in tool_calls
                if is_new:
                    tool_calls[index] = {"id": "", "name": "", "arguments": ""}
                current = tool_calls[index]
                function = getattr(delta_call, "function", None)
                for key, value in (("id", getattr(delta_call, "id", None)), ("name", getattr(function, "name", None))):
                    if value is None:
                        continue
                    if type(value) is not str or not value:
                        raise LLMProtocolError("OpenAI tool identity fields must be non-empty strings.")
                    if current[key] and current[key] != value:
                        raise LLMProtocolError("OpenAI tool delta returned a conflicting native identity.")
                    current[key] = value
                if function is not None:
                    arguments = getattr(function, "arguments", None)
                    if arguments is not None:
                        if type(arguments) is not str:
                            raise LLMProtocolError("OpenAI tool argument fragments must be strings.")
                        current["arguments"] += arguments
                if is_new:
                    yield ToolCallStarted(index=index, id=current["id"] or None, name=current["name"] or None)
            if reason is not None:
                stop_reason = reason

    parsed_tool_calls = []
    for current in tool_calls.values():
        arguments = current["arguments"]
        if not strict_tool_calls and not arguments:
            # Some providers finish zero-argument calls without JSON deltas.
            arguments = "{}"
        parsed_tool_calls.append(_tool_call(
            current["id"], current["name"], arguments, strict=strict_tool_calls,
        ))
    if strict_tool_calls:
        _require_unique_tool_ids(parsed_tool_calls)
    if stop_reason == "stop" and finalize_content is not None:
        tail = finalize_content()
        if tail:
            text_content += tail
            yield tail
    raw = {
        key: value for key, value in (
            ("reasoning_content", reasoning_content), ("refusal", refusal_content),
        ) if value
    }
    yield LLMResponse(
        content=text_content or None, tool_calls=parsed_tool_calls or None,
        raw=raw or None,
        input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens,
        stop_reason=stop_reason,
    )


def reject_tools_in_text_stream(tools: Optional[List[Dict[str, Any]]]) -> None:
    if tools:
        raise LLMProtocolError("Plain streaming does not accept tools; use the with-tools method.")


async def stream_text_only(
    client: Any,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    response_format: Optional[Type[BaseModel]] = None,
    passthrough_keys: Iterable[str] = STANDARD_COMPLETION_KWARGS,
    message_normalizer: MessageNormalizer = normalize_messages,
    *,
    content_filter: Optional[ContentFilter] = None,
    **kwargs: Any,
) -> AsyncIterator[Union[str, LLMResponse]]:
    """Project the canonical stream without accepting any tool evidence."""
    reject_tools_in_text_stream(tools)
    async with aclosing(stream_with_tool_calls(
        client, model, messages, None, response_format,
        passthrough_keys=passthrough_keys, message_normalizer=message_normalizer,
        content_filter=content_filter, **kwargs,
    )) as stream:
        async for item in stream:
            if isinstance(item, ToolCallStarted) or (
                isinstance(item, LLMResponse)
                and (item.has_tool_calls or item.stop_reason in {"tool_calls", "function_call"})
            ):
                raise LLMProtocolError("Plain streaming received unexpected tool evidence.")
            yield item
