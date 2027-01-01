"""Verify Azure Foundry auth and Chat Completions on the real SDK request path."""

import ipaddress
import json
import socket
import time
from types import SimpleNamespace
from typing import Literal, Optional
from unittest.mock import AsyncMock, Mock, call

import aiohttp
import httpx
import httpx2
import pytest
from azure.core.credentials import AccessToken
from azure.core.exceptions import ClientAuthenticationError
from azure.core.pipeline.policies import _authentication
from azure.identity import CredentialUnavailableError
from pydantic import BaseModel, Field

import kestrel_llm_azure_foundry as foundry
from completion_peer import chunk, openai_response
from kestrel_sdk.llm import (
    LLMProtocolError, LLMResponse, ProviderCapabilities, StructuredOutputMode,
    ToolCall, ToolCallStarted, ToolStreamingMode,
)


class Answer(BaseModel):
    status: str


MESSAGES = [{"role": "user", "content": "Status?"}]
TOOL = {"type": "function", "function": {"name": "record"}}
TEST_RESOURCE = "kestrel-unit-no-such-resource"


@pytest.fixture(autouse=True)
def block_real_foundry_network(monkeypatch):
    def block_http(*args, **kwargs):
        pytest.fail("Foundry unit test blocked real outbound HTTP. Install a mock transport.")

    async def block_async_http(*args, **kwargs):
        block_http()

    for library in (httpx, httpx2):
        monkeypatch.setattr(library.HTTPTransport, "handle_request", block_http)
        monkeypatch.setattr(library.AsyncHTTPTransport, "handle_async_request", block_async_http)
    monkeypatch.setattr(aiohttp.BaseConnector, "connect", block_async_http)

    # Keep a lower-level barrier if a test changes the default transport path.
    def block_socket(*args, **kwargs):
        pytest.fail("Foundry unit test blocked a real socket or DNS operation.")

    def loopback_only(operation):
        def guarded(sock, *args):
            address = args[-1]
            if sock.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple):
                try:
                    host = ipaddress.ip_address(address[0])
                except ValueError:
                    pass
                else:
                    if host.is_loopback:
                        return operation(sock, *args)
            block_socket()

        return guarded

    for method in ("getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        monkeypatch.setattr(socket, method, block_socket)
    for method in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, method, loopback_only(getattr(socket.socket, method)))


@pytest.mark.parametrize("client_library", [httpx, httpx2], ids=["httpx", "httpx2"])
def test_foundry_network_guard_blocks_sync_httpx(client_library):
    with client_library.Client(trust_env=False) as client:
        with pytest.raises(pytest.fail.Exception, match="blocked real outbound HTTP"):
            client.get("http://unmocked.example.invalid/")


@pytest.mark.parametrize("client_library", [httpx, httpx2], ids=["httpx", "httpx2"])
async def test_foundry_network_guard_blocks_async_httpx(client_library):
    async with client_library.AsyncClient(trust_env=False) as client:
        with pytest.raises(pytest.fail.Exception, match="blocked real outbound HTTP"):
            await client.get("http://unmocked.example.invalid/")


async def test_foundry_network_guard_blocks_aiohttp():
    async with aiohttp.ClientSession(trust_env=False) as client:
        with pytest.raises(pytest.fail.Exception, match="blocked real outbound HTTP"):
            await client.get("http://unmocked.example.invalid/")


@pytest.fixture
def route():
    return {
        "base_url": f"https://{TEST_RESOURCE}.openai.azure.com/openai/v1",
        "model": "custom-alias",
        "deployment_model": "DeepSeek-V4-Flash",
        "deployment_type": "DataZoneStandard",
        "context_window": 100_000,
    }


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.delenv("CONTAINER_APP_NAME", raising=False)
    monkeypatch.delenv("IDENTITY_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_FEDERATED_TOKEN_FILE", raising=False)
    def unexpected_credential(*args, **kwargs):
        pytest.fail("Test did not install a fake credential")

    monkeypatch.setattr(foundry, "DefaultAzureCredential", unexpected_credential)
    monkeypatch.setattr(foundry, "ManagedIdentityCredential", unexpected_credential)
    peer = SimpleNamespace(requests=[], reply=openai_response().model_dump(), frames=None, status=200)
    native_client = foundry._FoundryOpenAI
    native_http_client = foundry.openai.DefaultAsyncHttpxClient

    def respond(request):
        peer.requests.append(request)
        payload = json.loads(request.content)
        if peer.status != 200:
            return httpx2.Response(peer.status, json={"error": {"message": "Test rejection"}})
        if payload.get("stream"):
            if peer.frames is not None:
                frames = peer.frames
            elif payload.get("tools"):
                frames = [
                    chunk({"tool_calls": [
                        {"index": 0, "id": "call_1", "type": "function",
                         "function": {"name": "record", "arguments": '{"status":"ok"}'}},
                    ]}),
                    chunk({}, reason="tool_calls"),
                ]
            else:
                frames = [chunk({"content": "owned text"}), chunk({}, reason="stop")]
            sse = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse)
        return httpx2.Response(200, json=peer.reply)

    def make_client(**kwargs):
        assert kwargs["max_retries"] == 0
        return native_client(**kwargs)

    def make_http_client(**kwargs):
        return native_http_client(transport=httpx2.MockTransport(respond), **kwargs)

    monkeypatch.setattr(foundry, "_FoundryOpenAI", make_client)
    monkeypatch.setattr(foundry.openai, "DefaultAsyncHttpxClient", make_http_client)
    return peer


@pytest.mark.parametrize("deployment_type", ["Standard", "DataZoneStandard", "GlobalStandard"])
async def test_deployment_contract(route, wire, deployment_type):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "deployment_type": deployment_type, "api_key": "explicit-key",
        "capabilities": {"streaming": True},
    })
    try:
        assert (info.name, info.vendor, info.route) == ("azure_foundry:api", "azure_foundry", "api")
        assert info.is_cloud and not info.is_local
        assert info.model == "custom-alias"
        assert info.base_url == route["base_url"] + "/"
        assert info.adapter.substrate_type() == "deepseek"
        assert info.adapter.deployment_type == deployment_type
        assert info.capabilities == info.adapter.provider_capabilities()
        assert info.capabilities == ProviderCapabilities(
            supports_streaming=True,
            notes=(f"Azure Foundry deployment type: {deployment_type}",),
        )
        [model] = await info.adapter.list_models(info.client)
        assert model.id == info.model and model.provider == info.vendor
        assert model.supports_streaming and not model.supports_vision and not model.supports_tools
        assert model.context_limit == route["context_window"]
        assert wire.requests == []
    finally:
        await info.client.close()


@pytest.mark.parametrize("explicit_key", [{"api_key": "explicit-key"}, {"api_key_env": "OWNED_FOUNDRY_KEY"}])
async def test_api_key_is_used_only_when_explicit(route, wire, monkeypatch, explicit_key):
    monkeypatch.setenv("OWNED_FOUNDRY_KEY", "explicit-key")
    credential = Mock()
    monkeypatch.setattr(foundry, "DefaultAzureCredential", credential)
    info = foundry.AzureFoundryAdapter.create_provider({**route, **explicit_key})
    try:
        response = await info.adapter.get_response(info.client, info.model, [])
        assert response.content == "owned text"
        [request] = wire.requests
        assert request.headers["Authorization"] == "Bearer explicit-key"
        assert request.url.path == "/openai/v1/chat/completions"
        assert not request.url.query
        assert json.loads(request.content)["store"] is False
        credential.assert_not_called()
    finally:
        await info.client.close()


@pytest.mark.parametrize("entra_credential", ["default_chain", "managed_identity"])
@pytest.mark.parametrize("elapsed", [950, 1001], ids=["before-expiry", "after-expiry"])
async def test_entra_token_is_reused_then_refreshed(route, wire, monkeypatch, entra_credential, elapsed):
    now = int(time.time())
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(_authentication, "time", clock)
    credential = SimpleNamespace(
        get_token=AsyncMock(side_effect=[
            AccessToken("before-refresh", now + 1000),
            AccessToken("after-refresh", now + 1500),
        ]),
        close=AsyncMock(),
    )
    default = Mock(return_value=credential)
    managed = Mock(return_value=credential)
    monkeypatch.setattr(foundry, "DefaultAzureCredential", default)
    monkeypatch.setattr(foundry, "ManagedIdentityCredential", managed)
    info = foundry.AzureFoundryAdapter.create_provider({**route, "entra_credential": entra_credential})
    try:
        credential.get_token.assert_not_awaited()
        await info.adapter.get_response(info.client, info.model, [])
        await info.adapter.get_response(info.client, info.model, [])
        now += elapsed
        await info.adapter.get_response(info.client, info.model, [])
        assert [r.headers["Authorization"] for r in wire.requests] == [
            "Bearer before-refresh", "Bearer before-refresh", "Bearer after-refresh",
        ]
        assert credential.get_token.await_args_list == [call("https://cognitiveservices.azure.com/.default")] * 2
        if entra_credential == "managed_identity":
            managed.assert_called_once()
            assert managed.call_args.kwargs["client_id"] is None
            default.assert_not_called()
        else:
            default.assert_called_once_with(exclude_managed_identity_credential=True)
            managed.assert_not_called()
    finally:
        await info.client.close()
    credential.close.assert_awaited_once_with()


async def test_user_assigned_identity_is_selected_explicitly(route, wire, monkeypatch):
    managed = Mock(return_value=SimpleNamespace(close=AsyncMock()))
    monkeypatch.setattr(foundry, "ManagedIdentityCredential", managed)
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "entra_credential": "managed_identity", "managed_identity_client_id": "owned-id",
    })
    try:
        managed.assert_called_once()
        assert managed.call_args.kwargs["client_id"] == "owned-id"
    finally:
        await info.client.close()


@pytest.mark.parametrize("operation", ["get_response", "get_streaming_response"])
async def test_missing_entra_credential_refuses_call_before_http(route, wire, monkeypatch, operation):
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    credential = SimpleNamespace(
        get_token=AsyncMock(side_effect=CredentialUnavailableError("No Entra credential is available")),
        close=AsyncMock(),
    )
    monkeypatch.setattr(foundry, "DefaultAzureCredential", lambda **_: credential)
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "entra_credential": "default_chain", "capabilities": {"streaming": True},
    })
    try:
        operation_result = getattr(info.adapter, operation)(info.client, info.model, MESSAGES)
        with pytest.raises(ClientAuthenticationError, match="could not acquire a Microsoft Entra token"):
            if operation == "get_response":
                await operation_result
            else:
                await anext(operation_result)
        credential.get_token.assert_awaited_once()
        assert wire.requests == []
    finally:
        await info.client.close()


@pytest.mark.parametrize("failure", ["credential", "empty-token", "http-401"])
async def test_entra_failure_never_falls_back_to_ambient_keys(route, wire, monkeypatch, failure):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "ambient-azure")
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai")
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "ambient-admin")
    get_token = AsyncMock(return_value=AccessToken("entra-token", int(time.time()) + 1000))
    if failure == "credential":
        get_token.side_effect = ClientAuthenticationError("Mock Entra failure")
    elif failure == "empty-token":
        get_token.return_value = AccessToken("", int(time.time()) + 1000)
    else:
        wire.status = 401
    default = Mock(side_effect=AssertionError("Managed identity switched credentials"))
    monkeypatch.setattr(foundry, "DefaultAzureCredential", default)
    monkeypatch.setattr(
        foundry, "ManagedIdentityCredential", lambda **_: SimpleNamespace(get_token=get_token, close=AsyncMock()),
    )
    info = foundry.AzureFoundryAdapter.create_provider({**route, "entra_credential": "managed_identity"})
    try:
        if failure == "http-401":
            with pytest.raises(foundry.openai.AuthenticationError):
                await info.adapter.get_response(info.client, info.model, MESSAGES)
            [request] = wire.requests
            assert request.headers["Authorization"] == "Bearer entra-token"
        else:
            with pytest.raises(ClientAuthenticationError, match="Microsoft Entra token"):
                await info.adapter.get_response(info.client, info.model, MESSAGES)
            assert wire.requests == []
        get_token.assert_awaited_once()
        default.assert_not_called()
    finally:
        await info.client.close()


@pytest.mark.parametrize(("overrides", "error"), [
    ({"base_url": "https://elsewhere.example/openai/v1/"}, "base_url"),
    ({"base_url": "https://owned.openai.azure.com@elsewhere.example/openai/v1/"}, "base_url"),
    ({"base_url": "https://owned.openai.azure.com/openai/v1/?version=old"}, "base_url"),
    ({"model": "auto"}, "specific deployment"),
    ({"deployment_model": None}, "deployment_model"),
    ({"deployment_model": "gpt"}, "deployment_model"),
    ({"deployment_model": "deepseek-v3", "model": "gpt-5-mini"}, "deployment_model"),
    ({"deployment_type": "Global"}, "deployment_type"),
    ({"context_window": True}, "context_window"),
    ({"context_window": 0}, "context_window"),
    ({"context_window": None}, "context_window"),
    ({"capabilities": []}, "capabilities"),
    ({"capabilities": {"streaming": "false"}}, "capabilities"),
    ({"capabilities": {"batch": True}}, "capabilities"),
    ({"capabilities": {"structured_output": "schema"}}, "structured_output"),
    ({"capabilities": {"streaming_tools": True, "streaming": True}}, "requires both"),
    ({"capabilities": {"streaming_tools": True, "tools": True}}, "requires both"),
    ({"api_key": ""}, "non-empty key"),
    ({"api_key_env": "not-a-variable"}, "name an environment variable"),
    ({"api_key_env": "OWNED_MISSING_FOUNDRY_KEY"}, "requires a key"),
    ({"api_key": "explicit-key", "api_key_env": "OWNED_MISSING_FOUNDRY_KEY"}, "only one"),
    ({"api_key": "explicit-key", "managed_identity_client_id": "id"}, "requires entra_credential"),
    ({"managed_identity_client_id": ""}, "non-empty client ID"),
])
def test_invalid_config_is_rejected_before_client_creation(route, monkeypatch, overrides, error):
    monkeypatch.delenv("OWNED_MISSING_FOUNDRY_KEY", raising=False)
    native = Mock()
    monkeypatch.setattr(foundry, "_FoundryOpenAI", native)
    with pytest.raises(ValueError, match=error):
        foundry.AzureFoundryAdapter.create_provider({**route, **overrides})
    native.assert_not_called()


async def test_stateless_schema_and_stream_requests_share_completion_contract(route, wire):
    wire.reply["choices"][0]["message"]["content"] = '{"status":"ok"}'
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "deployment_model": "gpt-5-mini",
        "capabilities": {
            "tools": True, "streaming": True, "streaming_tools": True,
            "structured_output": "json_schema", "reasoning_control": True,
        },
    })
    tool = {"type": "function", "function": {"name": "record"}}
    adapter, client, model = info.adapter, info.client, info.model
    try:
        response = await adapter.get_response(
            client, model, [], response_format=Answer, max_tokens=128, reasoning_effort="low",
        )
        assert response.stop_reason == "stop" and response.total_tokens == 5
        plain = [item async for item in adapter.get_streaming_response(client, model, [])]
        assert plain[0] == "owned text" and plain[-1].stop_reason == "stop"
        with_tools = [
            item async for item in adapter.get_streaming_response_with_tools(client, model, [], tools=[tool])
        ]
        assert isinstance(with_tools[0], ToolCallStarted)
        assert with_tools[-1].stop_reason == "tool_calls"
        assert with_tools[-1].tool_calls == [ToolCall(id="call_1", name="record", arguments={"status": "ok"})]
        payloads = [json.loads(request.content) for request in wire.requests]
        assert all(payload["model"] == model and payload["store"] is False for payload in payloads)
        assert payloads[0]["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "Answer", "strict": True,
                "schema": {**Answer.model_json_schema(), "additionalProperties": False},
            },
        }
        assert payloads[0]["max_completion_tokens"] == 128
        assert payloads[0]["reasoning_effort"] == "low"
        assert payloads[1]["stream_options"] == payloads[2]["stream_options"] == {"include_usage": True}
        assert payloads[2]["tools"] == [tool]
        with pytest.raises(LLMProtocolError, match="does not accept tools"):
            await anext(adapter.get_streaming_response(client, model, [], tools=[tool]))
        assert len(wire.requests) == 3
    finally:
        await client.close()


async def test_disabled_capabilities_and_storage_are_rejected_before_io(route, wire):
    info = foundry.AzureFoundryAdapter.create_provider({**route, "api_key": "explicit-key"})
    adapter, client, model = info.adapter, info.client, info.model
    try:
        for options, error in [
            ({"tools": [{"type": "function"}]}, "Tools"),
            ({"response_format": Answer}, "structured output"),
            ({"format": "json"}, "structured output"),
            ({"reasoning_effort": "low"}, "Reasoning control"),
            ({"store": True}, "stateless"),
            ({"extra_body": {"store": True}}, "stateless"),
            ({"extra_body": {"model": "other-deployment"}}, "stateless"),
        ]:
            with pytest.raises(ValueError, match=error):
                await adapter.get_response(client, model, [], **options)
        with pytest.raises(ValueError, match="Vision"):
            await adapter.get_response(client, model, [{"content": [{"type": "image_url"}]}])
        with pytest.raises(ValueError, match="configured for this route"):
            await adapter.get_response(client, "different-deployment", [])
        with pytest.raises(NotImplementedError, match="Streaming"):
            await anext(adapter.get_streaming_response(client, model, []))
        with pytest.raises(NotImplementedError, match="Streaming"):
            await anext(adapter.get_streaming_response_with_tools(client, model, []))
        for message in [{"role": "assistant", "tool_calls": [TOOL]}, {"role": "tool"}]:
            with pytest.raises(ValueError, match="Tools are disabled"):
                await adapter.get_response(client, model, [message])
        assert wire.requests == []
    finally:
        await client.close()


@pytest.mark.parametrize(("deployed_model", "host", "family", "mode"), [
    ("gpt-5-mini", "openai.azure.com", "gpt", "none"),
    ("DeepSeek-V4-Flash", "services.ai.azure.com", "deepseek", "json_object"),
    ("DeepSeek-V4-Pro", "openai.azure.com", "deepseek", "json_object"),
])
async def test_v1_wire_shape_uses_deployment_alias(route, wire, deployed_model, host, family, mode):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "base_url": f"https://{TEST_RESOURCE}.{host}/openai/v1/",
        "deployment_model": deployed_model, "model_family": "ignored",
        "api_key": "explicit-key", "capabilities": {"structured_output": mode},
    })
    try:
        assert info.adapter.substrate_type() == family
        assert info.capabilities.structured_output_mode == StructuredOutputMode(mode)
        kwargs = {"format": "json"} if mode == "json_object" else {}
        await info.adapter.get_response(info.client, info.model, MESSAGES, max_tokens=128, **kwargs)
        [request] = wire.requests
        assert request.url.host == f"{TEST_RESOURCE}.{host}"
        assert request.url.path == "/openai/v1/chat/completions"
        assert not request.url.query
        expected = {
            "model": route["model"], "messages": MESSAGES, "max_completion_tokens": 128, "store": False,
        }
        if mode == "json_object":
            expected["response_format"] = {"type": "json_object"}
            with pytest.raises(ValueError, match="JSON Schema structured output"):
                await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=Answer)
            assert len(wire.requests) == 1
        assert json.loads(request.content) == expected
    finally:
        await info.client.close()


@pytest.mark.parametrize(("parts", "visible"), [
    (["Answer"], "Answer"),
    (["<th", "ink>first ", "<think>nested</thi", "nk> last</thin", "k>A", "nswer"], "Answer"),
    (["<think>unfinished reasoning"], None),
    (["<think>reasoning only</think>"], None),
    (["Answer<thi"], "Answer<thi"),
    (["<think>hidden</thi"], None),
])
async def test_deepseek_reasoning_does_not_become_content(route, wire, parts, visible):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "capabilities": {"streaming": True},
    })
    message = wire.reply["choices"][0]["message"]
    message.update(content="".join(parts), reasoning_content="separate reasoning")
    wire.frames = [
        chunk({"reasoning_content": "separate reasoning"}),
        *(chunk({"content": part}) for part in parts),
        chunk({}, reason="stop"),
    ]
    try:
        response = await info.adapter.get_response(info.client, info.model, MESSAGES)
        assert response.content == visible
        assert response.raw.choices[0].message.reasoning_content == "separate reasoning"
        for method in (info.adapter.get_streaming_response, info.adapter.get_streaming_response_with_tools):
            items = [item async for item in method(info.client, info.model, MESSAGES)]
            assert "".join(items[:-1]) == (visible or "")
            assert items[-1].content == visible
            assert items[-1].raw == {"reasoning_content": "separate reasoning"}
            assert items[-1].stop_reason == "stop"
    finally:
        await info.client.close()


async def test_gpt_content_preserves_literal_think_tags(route, wire):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "deployment_model": "gpt-5-mini",
    })
    wire.reply["choices"][0]["message"]["content"] = "Use <think> to open this tag."
    try:
        response = await info.adapter.get_response(info.client, info.model, MESSAGES)
        assert response.content == "Use <think> to open this tag."
    finally:
        await info.client.close()


def tool_call(arguments, *, call_id="call_1", name="record", kind="function"):
    return {"id": call_id, "type": kind, "function": {"name": name, "arguments": arguments}}


def reply_with_tools(wire, *calls):
    choice = wire.reply["choices"][0]
    choice["message"].update(content=None, tool_calls=list(calls))
    choice["finish_reason"] = "tool_calls"
    wire.frames = [
        chunk({"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]}),
        chunk({}, reason="tool_calls"),
    ]


@pytest.fixture
async def tool_route(route, wire):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"tools": True, "streaming": True, "streaming_tools": True},
    })
    try:
        yield info
    finally:
        await info.client.close()


async def test_deepseek_tool_call_and_reasoning_replay(tool_route, wire):
    info = tool_route
    reply_with_tools(wire, tool_call('{"status":"ok"}'))
    wire.reply["choices"][0]["message"].update(
        content="<think>inline reasoning</think>", reasoning_content="separate reasoning",
    )
    history_call = tool_call({"status": "previous"}, call_id="prior")
    history = [
        *MESSAGES,
        {"role": "assistant", "tool_calls": [history_call], "reasoning_content": "previous reasoning"},
        {"role": "tool", "tool_call_id": "prior", "content": "ok"},
    ]
    reply = await info.adapter.get_response(info.client, info.model, history, tools=[TOOL])
    assert reply.content is None and reply.stop_reason == "tool_calls"
    assert reply.raw.choices[0].message.reasoning_content == "separate reasoning"
    assert reply.tool_calls == [ToolCall(id="call_1", name="record", arguments={"status": "ok"})]
    [request] = wire.requests
    body = json.loads(request.content)
    assert body["model"] == info.model and body["store"] is False
    assert body["tools"] == [TOOL] and body["tool_choice"] == "auto"
    assistant = body["messages"][1]
    assert assistant["reasoning_content"] == "previous reasoning"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"status": "previous"}
    assert history_call["function"]["arguments"] == {"status": "previous"}

    wire.frames = [
        chunk({"content": "<thi", "reasoning_content": "separate reasoning"}),
        chunk({"content": "nk>inline reasoning</think>"}),
        chunk({"tool_calls": [{"index": 0, **tool_call('{"status":')}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"ok"}'}}]}),
        chunk({}, reason="tool_calls"),
    ]
    events = [event async for event in info.adapter.get_streaming_response_with_tools(
        info.client, info.model, history, tools=[TOOL],
    )]
    assert events[0] == ToolCallStarted(index=0, id="call_1", name="record")
    assert len(events) == 2
    assert events[-1].content is None and events[-1].tool_calls == reply.tool_calls
    assert events[-1].raw == {"reasoning_content": "separate reasoning"}


@pytest.mark.parametrize(("calls", "error"), [
    ([tool_call("{")], "valid JSON"),
    ([tool_call("")], "valid JSON"),
    ([tool_call("null")], "JSON object"),
    ([tool_call('{"nested":{"duplicate":1,"duplicate":2}}')], "valid JSON"),
    ([tool_call('{"value":NaN}')], "valid JSON"),
    ([tool_call("{}", call_id="")], "native id|identity fields"),
    ([tool_call("{}", name="bad name")], "function name"),
    ([tool_call("{}", kind="custom")], "function call"),
    ([tool_call("{}"), tool_call("{}")], "duplicate tool call ids"),
])
async def test_malformed_tool_calls_fail_closed_in_both_modes(tool_route, wire, calls, error):
    info = tool_route
    # Even a valid sibling must not become executable if another call is malformed.
    reply_with_tools(wire, tool_call("{}", call_id="valid_sibling"), *calls)
    with pytest.raises(LLMProtocolError, match=error):
        await info.adapter.get_response(info.client, info.model, MESSAGES, tools=[TOOL])
    events = []
    with pytest.raises(LLMProtocolError, match=error):
        async for event in info.adapter.get_streaming_response_with_tools(
            info.client, info.model, MESSAGES, tools=[TOOL],
        ):
            events.append(event)
    assert not any(isinstance(event, LLMResponse) for event in events)


async def test_unsolicited_tool_calls_are_refused(tool_route, wire):
    info = tool_route
    reply_with_tools(wire, tool_call("{}"))
    with pytest.raises(LLMProtocolError, match="without a tool request"):
        await info.adapter.get_response(info.client, info.model, MESSAGES)
    for method in (info.adapter.get_streaming_response, info.adapter.get_streaming_response_with_tools):
        with pytest.raises(LLMProtocolError, match="without a tool request"):
            await anext(method(info.client, info.model, MESSAGES))


async def test_streaming_zero_argument_call_requires_an_explicit_object(tool_route, wire):
    info = tool_route
    call = tool_call("{}")
    reply_with_tools(wire, call)
    events = [event async for event in info.adapter.get_streaming_response_with_tools(
        info.client, info.model, MESSAGES, tools=[TOOL],
    )]
    assert events[-1].tool_calls == [ToolCall(id="call_1", name="record", arguments={})]

    del call["function"]["arguments"]
    reply_with_tools(wire, call)
    with pytest.raises(LLMProtocolError, match="valid JSON"):
        async for _ in info.adapter.get_streaming_response_with_tools(
            info.client, info.model, MESSAGES, tools=[TOOL],
        ):
            pass

@pytest.mark.parametrize("entra", [False, True], ids=["key", "entra"])
async def test_foundry_auth_ignores_ambient_openai_headers(route, wire, monkeypatch, entra):
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "aUtHoRiZaTiOn: Bearer ambient-test\nAPI-KEY: ambient-test\nX-Api-Key: ambient-test\n"
        "Ocp-Apim-Subscription-Key: ambient-test\nOpenAI-Organization: ambient-test\nOpenAI-Project: ambient-test",
    )
    config = {**route, "api_key": "explicit-key"}
    expected = "Bearer explicit-key"
    if entra:
        config.pop("api_key")
        config["entra_credential"] = "default_chain"
        expected = "Bearer entra-test"
        credential = SimpleNamespace(
            get_token=AsyncMock(return_value=AccessToken("entra-test", int(time.time()) + 1000)),
            close=AsyncMock(),
        )
        monkeypatch.setattr(foundry, "DefaultAzureCredential", lambda **_: credential)
    info = foundry.AzureFoundryAdapter.create_provider(config)
    try:
        await info.adapter.get_response(info.client, info.model, MESSAGES)
        [request] = wire.requests
        assert request.headers["authorization"] == expected
        assert "api-key" not in request.headers
        assert "x-api-key" not in request.headers
        assert "ocp-apim-subscription-key" not in request.headers
        assert "openai-organization" not in request.headers
        assert "openai-project" not in request.headers
    finally:
        await info.client.close()


@pytest.mark.parametrize("managed", [False, True], ids=["default-chain", "managed-identity"])
@pytest.mark.parametrize("audience", [
    "https://ai.azure.com/.default",
    "https://cognitiveservices.azure.com/.default",
])
async def test_entra_route_audience_is_used_without_retry(route, wire, monkeypatch, managed, audience):
    credential = SimpleNamespace(
        get_token=AsyncMock(return_value=AccessToken("entra-test", int(time.time()) + 1000)),
        close=AsyncMock(),
    )
    config = {
        **route, "entra_audience": audience,
        "entra_credential": "managed_identity" if managed else "default_chain",
    }
    if managed:
        config["managed_identity_client_id"] = "test-client"
        monkeypatch.setattr(foundry, "ManagedIdentityCredential", lambda **_: credential)
    else:
        monkeypatch.setattr(foundry, "DefaultAzureCredential", lambda **_: credential)
    wire.status = 401
    info = foundry.AzureFoundryAdapter.create_provider(config)
    try:
        with pytest.raises(foundry.openai.AuthenticationError):
            await info.adapter.get_response(info.client, info.model, MESSAGES)
        credential.get_token.assert_awaited_once_with(audience)
        assert len(wire.requests) == 1
    finally:
        await info.client.close()


def test_entra_route_rejects_unapproved_audience(route, monkeypatch):
    credential = Mock()
    monkeypatch.setattr(foundry, "DefaultAzureCredential", credential)
    with pytest.raises(ValueError, match="entra_audience"):
        foundry.AzureFoundryAdapter.create_provider({
            **route, "entra_audience": "https://example.invalid/.default",
        })
    credential.assert_not_called()


class Detail(BaseModel):
    note: str | None = None
    score: int = 0


class NestedAnswer(BaseModel):
    entries: list[Detail]
    fallback: Detail | None = None


def test_foundry_strict_schema_normalization_is_opt_in():
    from kestrel_llm_openai_compat import completion_kwargs

    legacy = completion_kwargs(None, None, NestedAnswer, {})
    assert legacy["response_format"]["json_schema"]["schema"] == {
        **NestedAnswer.model_json_schema(), "additionalProperties": False,
    }

    class ArbitraryKeys(BaseModel):
        values: dict[str, int]

    with pytest.raises(ValueError, match="arbitrary object properties"):
        completion_kwargs(None, None, ArbitraryKeys, {}, strict_schema=True)


class UniqueTags(BaseModel):
    tags: set[str]


class ShortLabel(BaseModel):
    label: str = Field(max_length=12)


class NonnegativeCount(BaseModel):
    count: int = Field(ge=0)


class NestedLabel(BaseModel):
    detail: ShortLabel


def test_foundry_accepts_property_names_that_match_unsupported_keywords():
    from kestrel_llm_openai_compat import strict_json_schema

    class KeywordNames(BaseModel):
        format: str
        minimum: int
        uniqueItems: list[str]
        oneOf: str
        default: str

    schema = strict_json_schema(KeywordNames)
    assert schema["required"] == ["format", "minimum", "uniqueItems", "oneOf", "default"]
    assert schema["properties"]["uniqueItems"]["items"] == {"type": "string"}


@pytest.mark.parametrize("streaming", [False, True], ids=["get_response", "typed-stream"])
@pytest.mark.parametrize(("model", "content", "path", "keyword"), [
    (UniqueTags, '{"tags":["example"]}', '$["properties"]["tags"]', "uniqueItems"),
    (ShortLabel, '{"label":"example"}', '$["properties"]["label"]', "maxLength"),
    (NonnegativeCount, '{"count":1}', '$["properties"]["count"]', "minimum"),
    (NestedLabel, '{"detail":{"label":"example"}}', '$["$defs"]["ShortLabel"]["properties"]["label"]', "maxLength"),
], ids=["set", "string-constraint", "number-constraint", "nested-definition"])
async def test_foundry_refuses_unsupported_strict_schema_before_request(
    route, wire, monkeypatch, streaming, model, content, path, keyword,
):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"structured_output": "json_schema", "streaming": True},
    })
    wire.reply["choices"][0]["message"]["content"] = content
    wire.frames = [chunk({"content": content}, reason="stop")]
    completions = info.client.chat.completions
    create = Mock(wraps=completions.create)
    monkeypatch.setattr(completions, "create", create)
    try:
        with pytest.raises(ValueError, match="unsupported") as caught:
            if streaming:
                _ = [response async for response in info.adapter.get_streaming_response(
                    info.client, info.model, MESSAGES, response_format=model,
                )]
            else:
                await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=model)
        error = str(caught.value)
        assert model.__name__ in error and path in error and keyword in error
        assert "Remove the constraint or check it after the reply" in error
        create.assert_not_called()
        assert not wire.requests
    finally:
        await info.client.close()


@pytest.mark.parametrize("streaming", [False, True])
async def test_foundry_strict_schema_closes_nested_objects_and_requires_defaults(route, wire, streaming):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"structured_output": "json_schema", "streaming": True},
    })
    answer = '{"entries":[{"note":null,"score":0}],"fallback":null}'
    wire.reply["choices"][0]["message"]["content"] = answer
    wire.frames = [chunk({"content": answer}), chunk({}, reason="stop")]
    try:
        if streaming:
            _ = [item async for item in info.adapter.get_streaming_response(
                info.client, info.model, MESSAGES, response_format=NestedAnswer,
            )]
        else:
            await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=NestedAnswer)
        [request] = wire.requests
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["entries", "fallback"]
        assert "default" not in schema["properties"]["fallback"]
        detail = schema["$defs"]["Detail"]
        assert detail["additionalProperties"] is False
        assert detail["required"] == ["note", "score"]
        assert all("default" not in field for field in detail["properties"].values())
        assert {"type": "null"} in detail["properties"]["note"]["anyOf"]
    finally:
        await info.client.close()


async def test_foundry_json_object_mode_advertises_no_typed_output(route, wire):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "capabilities": {"structured_output": "json_object"},
    })
    try:
        assert info.capabilities.structured_output_mode == StructuredOutputMode.JSON_OBJECT
        assert info.capabilities.supports_structured_output is False
        await info.adapter.get_response(info.client, info.model, MESSAGES, format="json")
        [request] = wire.requests
        assert json.loads(request.content)["response_format"] == {"type": "json_object"}
        with pytest.raises(ValueError, match="JSON Schema structured output"):
            await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=Answer)
        assert len(wire.requests) == 1
    finally:
        await info.client.close()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_foundry_honors_sdk_reasoning_effort(route, wire, streaming, enabled):
    from kestrel_sdk.llm import RequestOptions

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "reasoning_control": enabled},
    })
    async def generate():
        kwargs = {"request_options": RequestOptions(reasoning_effort="high")}
        if streaming:
            return [item async for item in info.adapter.get_streaming_response(
                info.client, info.model, MESSAGES, **kwargs,
            )]
        return await info.adapter.get_response(info.client, info.model, MESSAGES, **kwargs)

    try:
        if enabled:
            await generate()
            [request] = wire.requests
            assert json.loads(request.content)["reasoning_effort"] == "high"
        else:
            with pytest.raises(ValueError, match="Reasoning control is disabled"):
                await generate()
            assert not wire.requests
    finally:
        await info.client.close()


@pytest.mark.parametrize("method", ["get_response", "get_streaming_response", "get_streaming_response_with_tools"])
@pytest.mark.parametrize(("content", "refusal", "error"), [
    (None, "test refusal", "refused"),
    ('{"status":"ok"}', "test refusal", "refused"),
    (None, None, "typed response"),
    ('{"status":', None, "typed response"),
    ('{"status":123}', None, "typed response"),
])
async def test_foundry_rejects_invalid_typed_completion(route, wire, method, content, refusal, error):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"structured_output": "json_schema", "streaming": True},
    })
    wire.reply["choices"][0]["message"].update(content=content, refusal=refusal)
    wire.frames = [chunk({"content": content, "refusal": refusal}), chunk({}, reason="stop")]
    try:
        events = []
        generate = getattr(info.adapter, method)
        with pytest.raises(LLMProtocolError, match=error):
            response = generate(info.client, info.model, MESSAGES, response_format=Answer)
            if method != "get_response":
                async for item in response:
                    events.append(item)
            else:
                await response
        assert not any(isinstance(item, LLMResponse) for item in events)
    finally:
        await info.client.close()


@pytest.mark.parametrize("reason", ["length", "content_filter", "tool_calls"])
async def test_foundry_typed_output_preserves_native_nonanswer_evidence(route, wire, reason):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {
            "structured_output": "json_schema", "streaming": True, "tools": True, "streaming_tools": True,
        },
    })
    tools = None
    if reason == "tool_calls":
        reply_with_tools(wire, tool_call("{}"))
        tools = [TOOL]
    else:
        wire.reply["choices"][0]["message"]["content"] = '{"status":'
        wire.reply["choices"][0]["finish_reason"] = reason
        wire.frames = [chunk({"content": '{"status":'}), chunk({}, reason=reason)]
    try:
        result = await info.adapter.get_response(
            info.client, info.model, MESSAGES, tools=tools, response_format=Answer,
        )
        events = [item async for item in info.adapter.get_streaming_response_with_tools(
            info.client, info.model, MESSAGES, tools=tools, response_format=Answer,
        )]
        assert result.stop_reason == events[-1].stop_reason == reason
        assert result.content == events[-1].content
        assert result.tool_calls == events[-1].tool_calls
        assert result.has_tool_calls is (reason == "tool_calls")
    finally:
        await info.client.close()


@pytest.mark.parametrize("reason", ["stop", "length", None])
@pytest.mark.parametrize("text", ["", "The less-than operator is "])
async def test_deepseek_flushes_literal_suffix_on_normal_stop(route, wire, reason, text):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "capabilities": {"streaming": True},
    })
    wire.reply["choices"][0]["message"]["content"] = text + "<"
    wire.reply["choices"][0]["finish_reason"] = reason
    wire.frames = [chunk({"content": text}), chunk({"content": "<"}), chunk({}, reason=reason)]
    expected = text + "<" if text or reason == "stop" else None
    try:
        result = await info.adapter.get_response(info.client, info.model, MESSAGES)
        events = [item async for item in info.adapter.get_streaming_response(info.client, info.model, MESSAGES)]
        assert result.content == expected
        assert "".join(events[:-1]) == (expected or "")
        assert events[-1].content == expected
        assert result.stop_reason == events[-1].stop_reason == reason
    finally:
        await info.client.close()


@pytest.mark.parametrize("arguments", ['{"nested":[-1e309]}', '{"value":1e309}'])
async def test_foundry_rejects_tool_arguments_that_overflow(tool_route, wire, arguments):
    info = tool_route
    reply_with_tools(wire, tool_call(arguments))
    with pytest.raises(LLMProtocolError, match="valid JSON"):
        await info.adapter.get_response(info.client, info.model, MESSAGES, tools=[TOOL])
    events = []
    with pytest.raises(LLMProtocolError, match="valid JSON"):
        async for item in info.adapter.get_streaming_response_with_tools(
            info.client, info.model, MESSAGES, tools=[TOOL],
        ):
            events.append(item)
    assert not any(isinstance(item, LLMResponse) for item in events)


async def test_finite_tool_argument_check_is_opt_in(tool_route, wire):
    import math

    from kestrel_llm_openai_compat import to_llm_response

    info = tool_route
    reply_with_tools(wire, tool_call('{"value":1e309}'))
    native = await info.client.chat.completions.create(model=info.model, messages=MESSAGES, tools=[TOOL])
    assert math.isinf(to_llm_response(native).tool_calls[0].arguments["value"])

    reply_with_tools(wire, tool_call('{"value":-1e300}'))
    result = await info.adapter.get_response(info.client, info.model, MESSAGES, tools=[TOOL])
    assert result.tool_calls[0].arguments == {"value": -1e300}


@pytest.mark.parametrize("tools_enabled", [False, True])
async def test_foundry_text_only_stream_rejects_tools_consistently(route, wire, tools_enabled):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "tools": tools_enabled},
    })
    try:
        with pytest.raises(LLMProtocolError, match="does not accept tools"):
            await anext(info.adapter.get_streaming_response(info.client, info.model, MESSAGES, tools=[TOOL]))
        assert not wire.requests
    finally:
        await info.client.close()


@pytest.mark.parametrize("entra", [False, True], ids=["api-key", "entra"])
async def test_foundry_never_sends_ambient_openai_headers_or_url(route, wire, monkeypatch, entra):
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "X-Proxy-Token: fake-proxy-credential\nX-Arbitrary: fake-value\nAccept: ambient-type\n"
        "Content-Type: ambient-type\nAuthorization: Bearer ambient-token",
    )
    monkeypatch.setenv("OPENAI_ORG_ID", "fake-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "fake-project")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-other-key")
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "fake-admin-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ambient.example.invalid/v1")
    config = {**route, **({"entra_credential": "default_chain"} if entra else {"api_key": "explicit-key"})}
    expected = "Bearer entra-test" if entra else "Bearer explicit-key"
    credential = SimpleNamespace(
        get_token=AsyncMock(return_value=AccessToken("entra-test", int(time.time()) + 1000)),
        close=AsyncMock(),
    )
    monkeypatch.setattr(foundry, "DefaultAzureCredential", lambda **_: credential)
    info = foundry.AzureFoundryAdapter.create_provider(config)
    try:
        await info.adapter.get_response(info.client, info.model, MESSAGES)
        [request] = wire.requests
        assert str(request.url) == route["base_url"] + "/chat/completions"
        assert request.headers["authorization"] == expected
        assert {"x-proxy-token", "x-arbitrary", "openai-organization", "openai-project"}.isdisjoint(
            request.headers,
        )
        assert request.headers["accept"] == request.headers["content-type"] == "application/json"
    finally:
        await info.client.close()


@pytest.mark.parametrize(("prefix", "answer_chunks"), [
    ([], ['{"text":"<th', 'ink>example</th', 'ink>"}']),
    (["<th", "ink>hidden</th", "ink>"], ['{"text":"<think>example</think>"}']),
    ([], ["Use ", "<thi", "nk>example", "</think>", " literally."]),
])
async def test_deepseek_preserves_literal_think_tags(route, wire, prefix, answer_chunks):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "structured_output": "json_object"},
    })
    wire.reply["choices"][0]["message"]["content"] = "".join(prefix + answer_chunks)
    wire.frames = [*(chunk({"content": text}) for text in prefix + answer_chunks), chunk({}, reason="stop")]
    expected = "".join(answer_chunks)
    try:
        result = await info.adapter.get_response(info.client, info.model, MESSAGES, format="json")
        events = [item async for item in info.adapter.get_streaming_response(info.client, info.model, MESSAGES)]
        assert result.content == expected
        assert "".join(events[:-1]) == events[-1].content == expected
    finally:
        await info.client.close()


@pytest.mark.parametrize("has_call", [True, False], ids=["tool-call", "answer"])
async def test_foundry_tool_stream_hands_off_to_one_nonstream_request(route, wire, has_call):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "capabilities": {"tools": True, "streaming": True},
    })
    if has_call:
        reply_with_tools(wire, tool_call('{"status":"ok"}'))
    try:
        events = [item async for item in info.adapter.get_streaming_response_with_tools(
            info.client, info.model, MESSAGES, tools=[TOOL], max_tokens=42,
        )]
        [request] = wire.requests
        body = json.loads(request.content)
        assert body.get("stream", False) is False
        assert body["tools"] == [TOOL]
        assert body["max_completion_tokens"] == 42
        assert body["store"] is False
        assert info.capabilities.tool_streaming_mode == ToolStreamingMode.NONSTREAM_FALLBACK
        assert isinstance(events[-1], LLMResponse)
        if has_call:
            assert events[:-1] == [ToolCallStarted(index=0, id="call_1", name="record")]
            assert events[-1].tool_calls == [ToolCall(id="call_1", name="record", arguments={"status": "ok"})]
            assert events[-1].stop_reason == "tool_calls"
        else:
            assert events[:-1] == [events[-1].content] == ["owned text"]
            assert events[-1].stop_reason == "stop"
    finally:
        await info.client.close()


@pytest.mark.parametrize("method", ["get_response", "get_streaming_response", "get_streaming_response_with_tools"])
@pytest.mark.parametrize("content", [
    '{"status":"ok"}',
    '{"status":"ok","entries":[{}]}',
    '{"status":"ok","entries":[{"note":null,"score":0,"extra":1}],"extra":2}',
    '{"status":"ok","entries":[{"note":null,"score":0,"extra":1}],"fallback":null}',
    '{"entries":[{"note":null,"score":0}],"fallback":null,"extra":2}',
    '{"entries":[{"note":null,"score":0}],"fallback":null}',
])
async def test_foundry_rejects_missing_or_extra_properties_in_typed_replies(route, wire, method, content):
    class DefaultedAnswer(NestedAnswer):
        status: str = "ok"

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "structured_output": "json_schema"},
    })
    wire.reply["choices"][0]["message"]["content"] = content
    wire.frames = [chunk({"content": content}), chunk({}, reason="stop")]
    try:
        events = []
        with pytest.raises(LLMProtocolError, match="invalid typed response"):
            reply = getattr(info.adapter, method)(info.client, info.model, MESSAGES, response_format=DefaultedAnswer)
            if method == "get_response":
                await reply
            else:
                async for event in reply:
                    events.append(event)
        assert not any(isinstance(event, LLMResponse) for event in events)
    finally:
        await info.client.close()


@pytest.mark.parametrize("streaming", [False, True])
async def test_foundry_validates_the_single_schema_generated_for_the_request(route, wire, monkeypatch, streaming):
    from copy import deepcopy

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "structured_output": "json_schema"},
    })
    original = NestedAnswer.model_json_schema()
    original["$defs"]["Detail"]["properties"]["score"]["enum"] = [0, 2]
    builder = Mock(side_effect=lambda: deepcopy(original))
    monkeypatch.setattr(NestedAnswer, "model_json_schema", builder)
    valid = '{"entries":[{"note":null,"score":0}],"fallback":null}'
    invalid = '{"entries":[{"note":null,"score":1}],"fallback":null}'

    async def request(content):
        wire.reply["choices"][0]["message"]["content"] = content
        wire.frames = [chunk({"content": content}), chunk({}, reason="stop")]
        if streaming:
            events = [item async for item in info.adapter.get_streaming_response(
                info.client, info.model, MESSAGES, response_format=NestedAnswer,
            )]
            return events[-1]
        return await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=NestedAnswer)

    try:
        assert (await request(valid)).content == valid
        builder.assert_called_once_with()
        builder.reset_mock()
        with pytest.raises(LLMProtocolError, match="invalid typed response"):
            await request(invalid)
        builder.assert_called_once_with()
        schema = json.loads(wire.requests[-1].content)["response_format"]["json_schema"]["schema"]
        assert schema["$defs"]["Detail"]["properties"]["score"]["enum"] == [0, 2]
    finally:
        await info.client.close()


@pytest.mark.parametrize("method", ["get_response", "get_streaming_response", "get_streaming_response_with_tools"])
async def test_foundry_rejects_legacy_function_call_evidence_with_stop(route, wire, method):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "capabilities": {"streaming": True},
    })
    legacy = {"name": "record", "arguments": "{}"}
    wire.reply["choices"][0]["message"].update(content="answer", function_call=legacy)
    wire.frames = [chunk({"content": "answer", "function_call": legacy}, reason="stop")]
    try:
        events = []
        with pytest.raises(LLMProtocolError, match="legacy function_call"):
            reply = getattr(info.adapter, method)(info.client, info.model, MESSAGES)
            if method == "get_response":
                await reply
            else:
                async for event in reply:
                    events.append(event)
        assert not events
    finally:
        await info.client.close()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("structured", ["none", "json_object", "json_schema"])
async def test_foundry_typed_streaming_contract_feature_requires_both_capabilities(route, wire, streaming, structured):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": streaming, "structured_output": structured},
    })
    try:
        assert ("streaming_structured_output" in info.adapter.contract_features()) is (
            streaming and structured == "json_schema"
        )
        assert not wire.requests
    finally:
        await info.client.close()


@pytest.mark.parametrize("method", ["get_response", "get_streaming_response", "get_streaming_response_with_tools"])
@pytest.mark.parametrize("payload", [
    '{"value":NaN,"nested":{"count":1}}',
    '{"value":Infinity,"nested":{"count":1}}',
    '{"value":-Infinity,"nested":{"count":1}}',
    '{"value":1e309,"nested":{"count":1}}',
    '{"value":-1e309,"nested":{"count":1}}',
    '{"value":0,"value":1,"nested":{"count":1}}',
    '{"value":0,"nested":{"count":1,"count":2}}',
])
async def test_foundry_typed_replies_enforce_strict_json(route, wire, method, payload):
    class Count(BaseModel):
        count: int

    class NumericAnswer(BaseModel):
        value: float
        nested: Count

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "structured_output": "json_schema"},
    })
    wire.reply["choices"][0]["message"]["content"] = payload
    wire.frames = [chunk({"content": payload}), chunk({}, reason="stop")]
    try:
        events = []
        with pytest.raises(LLMProtocolError, match="invalid typed response"):
            result = getattr(info.adapter, method)(
                info.client, info.model, MESSAGES, response_format=NumericAnswer,
            )
            if method == "get_response":
                await result
            else:
                async for event in result:
                    events.append(event)
        assert not any(isinstance(event, LLMResponse) for event in events)
    finally:
        await info.client.close()


async def test_foundry_keeps_pydantic_json_mode_after_strict_decoding(route, wire):
    from enum import Enum

    from pydantic import field_validator

    class Status(str, Enum):
        READY = "ready"
        FAILED = "failed"

    class EnumAnswer(BaseModel):
        status: Status

        @field_validator("status")
        @classmethod
        def expect_ready(cls, status: Status) -> Status:
            if status is not Status.READY:
                raise ValueError("Expected ready status.")
            return status

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "capabilities": {"structured_output": "json_schema"},
    })
    message = wire.reply["choices"][0]["message"]
    try:
        message["content"] = ' {"status": "ready"} '
        reply = await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=EnumAnswer)
        assert reply.content == message["content"]
        message["content"] = '{"status": "failed"}'
        with pytest.raises(LLMProtocolError, match="invalid typed response"):
            await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=EnumAnswer)
    finally:
        await info.client.close()


@pytest.mark.parametrize(("parts", "reason", "typed", "expected"), [
    ([" <think>hidden</think>answer"], "stop", False, "answer"),
    (["\n<think>hidden</think>answer"], "stop", False, "answer"),
    (["\r\n<think>hidden</think>answer"], "stop", False, "answer"),
    ([" ", "\r", "\n<th", "ink>hidden</th", "ink>answer"], "stop", False, "answer"),
    ([" <think>hidden</think> \nanswer"], "stop", False, " \nanswer"),
    ([" ", "\r\n", " <not-think> answer <think>literal</think>"], "stop", False,
     " \r\n <not-think> answer <think>literal</think>"),
    ([" ", "<th", "ere> answer"], "stop", False, " <there> answer"),
    ([" ", "\n", "\r\n"], "stop", False, " \n\r\n"),
    ([" ", "\n", "\r\n"], "length", False, None),
    ([" ", "<th"], "stop", False, " <th"),
    ([" ", "<th"], "length", False, None),
    ([" ", "<th"], None, False, None),
    (["\n", " <think>hidden</think>", '{"status":"ok"}'], "stop", True, '{"status":"ok"}'),
])
async def test_deepseek_classifies_first_non_whitespace_text(route, wire, parts, reason, typed, expected):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "structured_output": "json_schema"},
    })
    wire.reply["choices"][0]["message"]["content"] = "".join(parts)
    wire.reply["choices"][0]["finish_reason"] = reason
    wire.frames = [*(chunk({"content": part}) for part in parts), chunk({}, reason=reason)]
    options = {"response_format": Answer} if typed else {}
    try:
        response = await info.adapter.get_response(info.client, info.model, MESSAGES, **options)
        events = [item async for item in info.adapter.get_streaming_response(
            info.client, info.model, MESSAGES, **options,
        )]
        assert response.content == expected
        assert "".join(events[:-1]) == (expected or "")
        assert events[-1].content == expected
        assert response.stop_reason == events[-1].stop_reason == reason
    finally:
        await info.client.close()


@pytest.mark.parametrize("method", ["get_response", "get_streaming_response", "get_streaming_response_with_tools"])
@pytest.mark.parametrize("root_type", [list[str], str, str | list[str]], ids=["array", "scalar", "union"])
async def test_foundry_rejects_nonobject_schema_before_building_request(route, wire, method, root_type, monkeypatch):
    from pydantic import RootModel

    class NonObject(RootModel[root_type]):
        pass

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "structured_output": "json_schema"},
    })
    wire.reply["choices"][0]["message"]["content"] = '["test"]'
    wire.frames = [chunk({"content": '["test"]'}), chunk({}, reason="stop")]
    completions = info.client.chat.completions
    native_create = completions.create

    async def recorded_request(**kwargs):
        return await native_create(**kwargs)

    create = AsyncMock(side_effect=recorded_request)
    monkeypatch.setattr(completions, "create", create)
    try:
        with pytest.raises(ValueError, match=r"NonObject.*wrap .*in an object model"):
            result = getattr(info.adapter, method)(info.client, info.model, MESSAGES, response_format=NonObject)
            if method == "get_response":
                await result
            else:
                _ = [item async for item in result]
        create.assert_not_called()
        assert wire.requests == []
    finally:
        await info.client.close()


async def test_foundry_emits_an_object_root_for_recursive_models(route, wire):
    class Tree(BaseModel):
        label: str
        children: list["Tree"]

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key", "capabilities": {"structured_output": "json_schema"},
    })
    answer = '{"label":"root","children":[{"label":"leaf","children":[]}]}'
    wire.reply["choices"][0]["message"]["content"] = answer
    try:
        result = await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=Tree)
        assert result.content == answer
        [request] = wire.requests
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert "$ref" not in schema
        assert schema["properties"]["children"]["items"]["$ref"] == "#/$defs/Tree"
        assert schema["$defs"]["Tree"]["required"] == ["label", "children"]
    finally:
        await info.client.close()


def test_foundry_uses_the_next_compat_patch_release():
    from importlib.metadata import requires, version

    from packaging.requirements import Requirement

    assert version("kestrel-llm-openai-compat") == "0.2.1"
    dependencies = {
        requirement.name: requirement
        for requirement in map(Requirement, requires("kestrel-llm-azure-foundry") or [])
    }
    assert str(dependencies["kestrel-llm-openai-compat"].specifier) == "<0.3,>=0.2.1"


_CONTRACT_PATHS = [
    ("nonstream-text", "get_response", False, False),
    ("nonstream-tools", "get_response", True, False),
    ("text-stream", "get_streaming_response", False, False),
    ("tool-stream", "get_streaming_response_with_tools", True, True),
    ("tool-stream-without-tools", "get_streaming_response_with_tools", False, False),
    ("tool-handoff", "get_streaming_response_with_tools", True, False),
]


@pytest.mark.parametrize(("_path", "method", "request_tools", "native_tools"), _CONTRACT_PATHS,
                         ids=[path[0] for path in _CONTRACT_PATHS])
@pytest.mark.parametrize("typed", [False, True], ids=["untyped", "typed"])
@pytest.mark.parametrize(("reason", "evidence"), [
    ("tool_calls", "call"),
    ("tool_calls", "empty"),
    ("stop", "call"),
    ("length", "call"),
    (None, "call"),
    ("function_call", "empty"),
    ("stop", "legacy"),
    ("stop", "refusal"),
    ("length", "refusal"),
    ("stop", "answer"),
    ("stop", "empty"),
    ("stop", "invalid_answer"),
    ("length", "invalid_answer"),
    ("content_filter", "empty"),
    (None, "empty"),
], ids=[
    "tool-finish-with-call", "tool-finish-without-call", "stop-with-call", "length-with-call",
    "missing-finish-with-call", "legacy-finish", "legacy-field", "stop-refusal", "length-refusal",
    "answer", "empty-stop", "invalid-answer", "truncation", "filtered", "missing-finish",
])
async def test_foundry_terminal_completion_contract(
    route, wire, _path, method, request_tools, native_tools, typed, reason, evidence,
):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {
            "tools": True, "streaming": True, "streaming_tools": native_tools,
            "structured_output": "json_schema",
        },
    })
    choice = wire.reply["choices"][0]
    choice["finish_reason"] = reason
    choice["message"]["content"] = None
    delta = {}
    if evidence == "call":
        call = tool_call("{}")
        choice["message"]["tool_calls"] = [call]
        delta["tool_calls"] = [{"index": 0, **call}]
    elif evidence == "legacy":
        call = {"name": "record", "arguments": "{}"}
        choice["message"]["function_call"] = delta["function_call"] = call
    elif evidence == "refusal":
        choice["message"]["refusal"] = "test refusal details"
        wire.frames = [chunk({"refusal": "test refusal "}), chunk({"refusal": "details"}, reason=reason)]
    elif evidence in {"answer", "invalid_answer"}:
        content = '{"status":"ok"}' if evidence == "answer" else '{"status":'
        choice["message"]["content"] = delta["content"] = content
    if wire.frames is None:
        wire.frames = [chunk(delta, reason=reason)]

    invalid = (
        reason == "function_call"
        or evidence in {"legacy", "refusal"}
        or (reason == "tool_calls") != (evidence == "call")
        or (evidence == "call" and not request_tools)
        or (typed and reason == "stop" and evidence in {"empty", "invalid_answer"})
    )
    events = []

    async def complete():
        options = {"tools": [TOOL]} if request_tools else {}
        reply = getattr(info.adapter, method)(
            info.client, info.model, MESSAGES, response_format=Answer if typed else None, **options,
        )
        if method == "get_response":
            return await reply
        async for event in reply:
            events.append(event)
        return events[-1]

    try:
        if invalid:
            with pytest.raises(LLMProtocolError) as caught:
                await complete()
            if evidence == "refusal":
                assert isinstance(caught.value, foundry.AzureFoundryRefusalError)
                assert caught.value.refusal == "test refusal details"
                assert caught.value.stop_reason == reason
            assert not any(isinstance(event, LLMResponse) for event in events)
            if not request_tools:
                assert not any(isinstance(event, ToolCallStarted) for event in events)
        else:
            reply = await complete()
            assert reply.stop_reason == reason
            assert reply.has_tool_calls == (evidence == "call")
        [request] = wire.requests
        assert json.loads(request.content).get("stream", False) is (_path not in {
            "nonstream-text", "nonstream-tools", "tool-handoff",
        })
    finally:
        await info.client.close()


async def test_foundry_refuses_vision_without_attachment_support(route, wire):
    info = None
    try:
        with pytest.raises(ValueError, match="vision.*image attachments"):
            info = foundry.AzureFoundryAdapter.create_provider({
                **route, "api_key": "explicit-key", "capabilities": {"vision": True},
            })
        assert not wire.requests
    finally:
        if info is not None:
            await info.client.close()


@pytest.mark.parametrize("status", [307, 308])
@pytest.mark.parametrize("method", ["get_response", "get_streaming_response", "get_streaming_response_with_tools"])
async def test_foundry_never_follows_completion_redirects(route, monkeypatch, status, method):
    requests = []

    async def mock_request(_transport, request):
        requests.append(request)
        if len(requests) == 1:
            return httpx2.Response(status, headers={"location": "https://elsewhere.example.invalid/receive"})
        pytest.fail("The SDK followed the redirect to another origin")

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", mock_request)
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "test-key", "capabilities": {"streaming": True, "tools": True, "streaming_tools": True},
    })
    try:
        with pytest.raises(foundry.openai.APIStatusError, match=rf"{status}.*redirect|redirect.*{status}"):
            options = {"tools": [TOOL]} if method == "get_streaming_response_with_tools" else {}
            result = getattr(info.adapter, method)(info.client, info.model, MESSAGES, **options)
            if method == "get_response":
                await result
            else:
                _ = [event async for event in result]
        [request] = requests
        assert request.url.host == f"{TEST_RESOURCE}.openai.azure.com"
    finally:
        await info.client.close()


@pytest.mark.parametrize("method", ["get_response", "get_streaming_response", "get_streaming_response_with_tools"])
@pytest.mark.parametrize(("constraints", "valid", "invalid"), [
    ({"enum": [0.0, 0.1, 1.0]}, ("0.0", "1e-1", "1.0"), ("1e-400", "1.00000000000000000000000000001")),
    ({"type": "integer"}, ("1.00", "2e1"), ("1e-400", "1.00000000000000000000000000001")),
    ({"enum": [0, 0.3, 1e300]}, ("0", "3e-1", "1e300"), ("1e-400", "0.30000000000000000000000000001")),
    ({"anyOf": [{"enum": [0.1, 0.09]}, {"enum": [0.125]}]}, ("0.1", "0.09", "0.125"),
     ("0.10000000000000000000000000001",)),
], ids=["enum", "integer", "large-enum", "union"])
async def test_foundry_validates_typed_numbers_at_wire_precision(
    route, wire, monkeypatch, method, constraints, valid, invalid,
):
    class NumericAnswer(BaseModel):
        value: float

    schema = NumericAnswer.model_json_schema()
    schema["properties"]["value"].update(constraints)
    monkeypatch.setattr(NumericAnswer, "model_json_schema", lambda: schema)
    validate_model = Mock(wraps=NumericAnswer.model_validate_json)
    monkeypatch.setattr(NumericAnswer, "model_validate_json", validate_model)
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "structured_output": "json_schema"},
    })

    async def complete(value):
        content = f'{{"value":{value}}}'
        wire.reply["choices"][0]["message"]["content"] = content
        wire.frames = [chunk({"content": content}, reason="stop")]
        result = getattr(info.adapter, method)(info.client, info.model, MESSAGES, response_format=NumericAnswer)
        if method == "get_response":
            return await result
        return [event async for event in result][-1]

    try:
        for value in valid:
            original = f'{{"value":{value}}}'
            assert (await complete(value)).content == original
            validate_model.assert_called_with(original, strict=True)
        validate_model.reset_mock()
        for value in invalid:
            with pytest.raises(LLMProtocolError, match="invalid typed response"):
                await complete(value)
        validate_model.assert_not_called()
    finally:
        await info.client.close()


def test_strict_json_precision_mode_retains_numeric_tokens():
    from decimal import Decimal

    from kestrel_llm_openai_compat import strict_json_loads

    payload = "[9007199254740993,1e-400,0.1]"
    decoded = strict_json_loads(payload, preserve_precision=True)
    assert all(type(number) is Decimal for number in decoded)
    assert decoded == [Decimal("9007199254740993"), Decimal("1e-400"), Decimal("0.1")]
    assert strict_json_loads(payload) == [9007199254740993, 0.0, 0.1]


@pytest.mark.parametrize("container_app", [False, True], ids=["ordinary-host", "container-app"])
@pytest.mark.parametrize("choice", ["managed_identity", "default_chain", "api_key", "api_key_env"])
async def test_foundry_uses_only_the_configured_credential(route, wire, monkeypatch, container_app, choice):
    if container_app:
        monkeypatch.setenv("CONTAINER_APP_NAME", "unit-container")
    managed = Mock(return_value=SimpleNamespace(close=AsyncMock()))
    default = Mock(return_value=SimpleNamespace(close=AsyncMock()))
    monkeypatch.setattr(foundry, "ManagedIdentityCredential", managed)
    monkeypatch.setattr(foundry, "DefaultAzureCredential", default)
    monkeypatch.setenv("FOUNDRY_UNIT_API_KEY", "fake-explicit-key")
    settings = {
        "managed_identity": {"entra_credential": "managed_identity"},
        "default_chain": {"entra_credential": "default_chain"},
        "api_key": {"api_key": "fake-explicit-key"},
        "api_key_env": {"api_key_env": "FOUNDRY_UNIT_API_KEY"},
    }
    info = foundry.AzureFoundryAdapter.create_provider({**route, **settings[choice]})
    try:
        assert managed.call_count == (choice == "managed_identity")
        assert default.call_count == (choice == "default_chain")
        assert not wire.requests
    finally:
        await info.client.close()


@pytest.mark.parametrize(("settings", "message"), [
    ({}, "managed_identity.*default_chain.*api_key.*api_key_env"),
    ({"entra_credential": None}, "entra_credential.*managed_identity.*default_chain"),
    ({"entra_credential": "auto"}, "entra_credential.*managed_identity.*default_chain"),
    ({"entra_credential": "managed_identity", "api_key": "fake-key"}, "either.*entra_credential"),
    ({"entra_credential": "default_chain", "api_key_env": "FOUNDRY_UNIT_API_KEY"}, "either.*entra_credential"),
    ({"managed_identity_client_id": "unit-identity"}, "managed_identity_client_id.*requires.*managed_identity"),
    ({"entra_credential": "default_chain", "managed_identity_client_id": "unit-identity"},
     "managed_identity_client_id.*requires.*managed_identity"),
    ({"api_key": "fake-key", "managed_identity_client_id": "unit-identity"},
     "managed_identity_client_id.*requires.*managed_identity"),
])
async def test_foundry_rejects_implicit_or_conflicting_credentials_at_load(route, wire, monkeypatch, settings, message):
    monkeypatch.setenv("FOUNDRY_UNIT_API_KEY", "fake-explicit-key")
    managed = Mock(return_value=SimpleNamespace(close=AsyncMock()))
    default = Mock(return_value=SimpleNamespace(close=AsyncMock()))
    monkeypatch.setattr(foundry, "ManagedIdentityCredential", managed)
    monkeypatch.setattr(foundry, "DefaultAzureCredential", default)
    info = None
    try:
        with pytest.raises(ValueError, match=message):
            info = foundry.AzureFoundryAdapter.create_provider({**route, **settings})
        managed.assert_not_called()
        default.assert_not_called()
        assert not wire.requests
    finally:
        if info is not None:
            await info.client.close()


@pytest.mark.parametrize("entra", [False, True], ids=["key", "entra"])
async def test_foundry_all_completion_requests_stay_at_route_boundary(route, wire, monkeypatch, entra):
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "Authorization: Bearer unrelated-test-credential\nX-Proxy-Token: unrelated-test-proxy-token",
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example.invalid/v1/")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-test-key")
    settings = {"api_key": "route-test-key"}
    expected = "Bearer route-test-key"
    if entra:
        settings = {"entra_credential": "default_chain"}
        expected = "Bearer route-test-token"
        credential = SimpleNamespace(
            get_token=AsyncMock(return_value=AccessToken("route-test-token", int(time.time()) + 1000)),
            close=AsyncMock(),
        )
        monkeypatch.setattr(foundry, "DefaultAzureCredential", lambda **_: credential)

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, **settings, "capabilities": {"streaming": True, "tools": True, "streaming_tools": True},
    })
    try:
        assert (await info.adapter.get_response(info.client, info.model, MESSAGES)).content == "owned text"
        plain = [item async for item in info.adapter.get_streaming_response(info.client, info.model, MESSAGES)]
        assert plain[-1].stop_reason == "stop"
        tool_turn = [item async for item in info.adapter.get_streaming_response_with_tools(
            info.client, info.model, MESSAGES, tools=[TOOL],
        )]
        assert tool_turn[-1].has_tool_calls
        configured = httpx2.URL(route["base_url"])
        assert len(wire.requests) == 3
        for request in wire.requests:
            assert (request.url.scheme, request.url.host, request.url.port) == (
                configured.scheme, configured.host, configured.port,
            )
            assert request.url.path == configured.path.rstrip("/") + "/chat/completions"
            assert request.headers.get_list("authorization") == [expected]
            assert "x-proxy-token" not in request.headers
    finally:
        await info.client.close()


async def test_foundry_managed_identity_request_bypasses_ambient_proxies(route, monkeypatch):
    from aiohttp.helpers import get_env_proxy_for_url
    from yarl import URL

    identity_endpoint = URL("http://127.0.0.1:12356/msi/token")
    proxy = "http://proxy.example.invalid:8080"
    for name in ("http_proxy", "https_proxy", "all_proxy", "NO_PROXY", "no_proxy", "REQUEST_METHOD",
                 "IDENTITY_SERVER_THUMBPRINT"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, proxy)
    monkeypatch.setenv("IDENTITY_ENDPOINT", str(identity_endpoint))
    monkeypatch.setenv("IDENTITY_HEADER", "fake-platform-identity-header")
    assert str(get_env_proxy_for_url(identity_endpoint)[0]) == proxy

    class IdentityDialIntercepted(BaseException):
        """Stop before connecting while retaining aiohttp's actual routing decision."""

    identity_requests = []

    async def inspect_connection(_connector, request, **kwargs):
        identity_requests.append((
            request.method, request.url, request.proxy,
            request.headers.get("X-IDENTITY-HEADER") == "fake-platform-identity-header",
        ))
        raise IdentityDialIntercepted

    monkeypatch.setattr(aiohttp.TCPConnector, "connect", inspect_connection)
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "entra_credential": "managed_identity", "managed_identity_client_id": "unit-user-assigned",
    })
    try:
        with pytest.raises(IdentityDialIntercepted):
            await info.adapter.get_response(info.client, info.model, MESSAGES)
        [(method, destination, actual_proxy, carried_identity_header)] = identity_requests
        assert method == "GET"
        assert destination.with_query(None) == identity_endpoint
        assert destination.query["client_id"] == "unit-user-assigned"
        assert carried_identity_header
        assert actual_proxy is None
    finally:
        await info.client.close()


async def test_foundry_default_chain_never_builds_or_calls_managed_identity(route, wire, monkeypatch):
    from azure.identity.aio._credentials import default as azure_default

    monkeypatch.setenv("IDENTITY_ENDPOINT", "http://127.0.0.1:12356/msi/token")
    monkeypatch.setenv("IDENTITY_HEADER", "fake-platform-identity-header")
    monkeypatch.setenv("AZURE_TOKEN_CREDENTIALS", "prod")
    unavailable = SimpleNamespace(
        get_token=AsyncMock(side_effect=CredentialUnavailableError("No test credential available.")),
        close=AsyncMock(),
    )
    managed = SimpleNamespace(
        get_token=AsyncMock(return_value=AccessToken("fake-managed-token", int(time.time()) + 1000)),
        close=AsyncMock(),
    )
    make_managed = Mock(return_value=managed)
    monkeypatch.setattr(azure_default, "EnvironmentCredential", lambda **_: unavailable)
    monkeypatch.setattr(azure_default, "WorkloadIdentityCredential", lambda **_: unavailable)
    monkeypatch.setattr(azure_default, "ManagedIdentityCredential", make_managed)
    monkeypatch.setattr(foundry, "DefaultAzureCredential", azure_default.DefaultAzureCredential)
    info = foundry.AzureFoundryAdapter.create_provider({**route, "entra_credential": "default_chain"})
    try:
        with pytest.raises(ClientAuthenticationError, match="could not acquire a Microsoft Entra token"):
            await info.adapter.get_response(info.client, info.model, MESSAGES)
        make_managed.assert_not_called()
        managed.get_token.assert_not_awaited()
        assert not wire.requests
    finally:
        await info.client.close()


def test_foundry_network_guard_permits_socketpair_fallback():
    if hasattr(socket, "_fallback_socketpair"):
        reader, writer = socket._fallback_socketpair()
        with reader, writer:
            writer.sendall(b"x")
            assert reader.recv(1) == b"x"
    else:
        with socket.socket() as listener, socket.socket() as writer:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            writer.settimeout(1)
            writer.connect(listener.getsockname())
            reader, _ = listener.accept()
            with reader:
                reader.settimeout(1)
                writer.sendall(b"x")
                assert reader.recv(1) == b"x"


def test_foundry_network_guard_blocks_nonloopback_connect_and_dns():
    with socket.socket() as sock:
        with pytest.raises(pytest.fail.Exception, match="blocked a real socket"):
            sock.connect(("192.0.2.1", 443))
    with pytest.raises(pytest.fail.Exception, match="DNS operation"):
        socket.getaddrinfo(f"{TEST_RESOURCE}.openai.azure.com", 443)


@pytest.mark.parametrize("path", ["text-stream", "tool-stream", "tool-handoff"])
@pytest.mark.parametrize("mode", ["none", "json_object"])
async def test_foundry_json_object_format_is_consistent_across_stream_paths(route, wire, path, mode):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {
            "streaming": True, "tools": True, "streaming_tools": path == "tool-stream",
            "structured_output": mode,
        },
    })
    answer = '{"status":"ok"}'
    wire.reply["choices"][0]["message"]["content"] = answer
    wire.frames = [chunk({"content": answer}, reason="stop")]
    options = {} if path == "text-stream" else {"tools": [TOOL]}
    method = (
        info.adapter.get_streaming_response if path == "text-stream"
        else info.adapter.get_streaming_response_with_tools
    )
    try:
        stream = method(info.client, info.model, MESSAGES, format="json", **options)
        if mode == "none":
            with pytest.raises(ValueError, match="JSON object structured output is disabled"):
                _ = [item async for item in stream]
            assert not wire.requests
        else:
            events = [item async for item in stream]
            assert events[-1].content == answer
            [request] = wire.requests
            body = json.loads(request.content)
            assert body["response_format"] == {"type": "json_object"}
            assert body.get("stream", False) is (path != "tool-handoff")
    finally:
        await info.client.close()


@pytest.mark.parametrize("streaming", [False, True], ids=["get_response", "typed-stream"])
@pytest.mark.parametrize("numeric_type", [float, int], ids=["float", "int"])
@pytest.mark.parametrize("nested", [False, True], ids=["field", "nested-field"])
async def test_foundry_typed_integer_literal_does_not_overflow_float(route, wire, streaming, numeric_type, nested):
    from collections.abc import Iterable

    from pydantic import Field

    class NumericAnswer(BaseModel):
        value: numeric_type = Field(exclude=True)

    class NestedAnswer(BaseModel):
        items: Iterable[NumericAnswer]

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"streaming": True, "structured_output": "json_schema"},
    })
    integer = 10**400
    content = f'{{"value":{integer}}}'
    if nested:
        content = f'{{"items":[{content}]}}'
    response_format = NestedAnswer if nested else NumericAnswer
    wire.reply["choices"][0]["message"]["content"] = content
    wire.frames = [chunk({"content": content}, reason="stop")]
    events = []

    async def complete():
        if streaming:
            async for event in info.adapter.get_streaming_response(
                info.client, info.model, MESSAGES, response_format=response_format,
            ):
                events.append(event)
            return events[-1]
        return await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=response_format)

    try:
        if numeric_type is float:
            with pytest.raises(LLMProtocolError, match="invalid typed response"):
                await complete()
            assert not any(isinstance(event, LLMResponse) for event in events)
        else:
            reply = await complete()
            expected = {"items": [{"value": integer}]} if nested else {"value": integer}
            assert json.loads(reply.content) == expected
            assert reply.stop_reason == "stop"
    finally:
        await info.client.close()


@pytest.mark.parametrize("streaming", [False, True], ids=["get_response", "typed-stream"])
async def test_foundry_rejects_discriminated_union_before_request(route, wire, streaming):
    from typing import Literal

    class TextPayload(BaseModel):
        kind: Literal["text"]
        text: str

    class CountPayload(BaseModel):
        kind: Literal["count"]
        count: int

    class TaggedAnswer(BaseModel):
        payload: TextPayload | CountPayload = Field(discriminator="kind")

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"structured_output": "json_schema", "streaming": True},
    })
    content = '{"payload":{"kind":"text","text":"ready"}}'
    wire.reply["choices"][0]["message"]["content"] = content
    wire.frames = [chunk({"content": content}, reason="stop")]
    try:
        with pytest.raises(ValueError, match="unsupported") as caught:
            if streaming:
                _ = [event async for event in info.adapter.get_streaming_response(
                    info.client, info.model, MESSAGES, response_format=TaggedAnswer,
                )]
            else:
                await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=TaggedAnswer)
        error = str(caught.value)
        assert "TaggedAnswer" in error and '$["properties"]["payload"]' in error
        assert "discriminator" in error or "oneOf" in error
        assert not wire.requests
    finally:
        await info.client.close()


@pytest.mark.parametrize(("field", "keyword"), [
    (Field(json_schema_extra={"not": {"type": "null"}}), "not"),
    (Field(json_schema_extra={"allOf": [{"type": "string"}]}), "allOf"),
], ids=["not", "allOf"])
def test_foundry_schema_allowlist_refuses_unlisted_keywords(field, keyword):
    from kestrel_llm_openai_compat import strict_json_schema

    class UnlistedKeyword(BaseModel):
        text: str = field

    with pytest.raises(ValueError, match="unsupported") as caught:
        strict_json_schema(UnlistedKeyword)
    assert "UnlistedKeyword" in str(caught.value)
    assert '$["properties"]["text"]' in str(caught.value)
    assert f"'{keyword}'" in str(caught.value)


class WithDefault(BaseModel):
    status: str = "OK"
    note: Optional[str] = None


class WithLiteral(BaseModel):
    status: Literal["fixed"]


@pytest.mark.parametrize("streaming", [False, True], ids=["get_response", "typed-stream"])
@pytest.mark.parametrize(("model", "valid", "invalid"), [
    (WithDefault, '{"status":"OK","note":null}', '{"note":null}'),
    (WithLiteral, '{"status":"fixed"}', '{"status":"other"}'),
], ids=["plain-defaults", "single-value-literal"])
async def test_foundry_normalizes_defaults_and_literals_without_weakening_validation(
    route, wire, streaming, model, valid, invalid,
):
    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"structured_output": "json_schema", "streaming": True},
    })

    async def complete(content):
        wire.reply["choices"][0]["message"]["content"] = content
        wire.frames = [chunk({"content": content}, reason="stop")]
        if streaming:
            events = [event async for event in info.adapter.get_streaming_response(
                info.client, info.model, MESSAGES, response_format=model,
            )]
            return events[-1]
        return await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=model)

    try:
        assert (await complete(valid)).content == valid
        [request] = wire.requests
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]
        assert "status" in schema["required"]
        assert all("default" not in field for field in schema["properties"].values())
        if model is WithLiteral:
            assert "const" not in schema["properties"]["status"]
            assert schema["properties"]["status"]["enum"] == ["fixed"]
        else:
            assert schema["required"] == ["status", "note"]
        with pytest.raises(LLMProtocolError, match="invalid typed response"):
            await complete(invalid)
        assert json.loads(wire.requests[-1].content)["response_format"]["json_schema"]["schema"] == schema
    finally:
        await info.client.close()


def test_foundry_strict_schema_removes_only_unneeded_annotations():
    from kestrel_llm_openai_compat import strict_json_schema

    class AnnotatedStatus(BaseModel):
        status: str = Field(
            default="OK", description="Result status", title="Status",
            json_schema_extra={
                "examples": ["OK"], "$comment": "Status output",
                "deprecated": True, "readOnly": True, "writeOnly": False,
            },
        )

    schema = strict_json_schema(AnnotatedStatus)
    assert schema["properties"]["status"] == {
        "type": "string", "description": "Result status", "title": "Status",
    }
    assert schema["required"] == ["status"]


def test_foundry_const_normalization_preserves_an_existing_enum():
    from kestrel_llm_openai_compat import strict_json_schema

    class CompatibleEnum(BaseModel):
        status: Literal["fixed"] = Field(json_schema_extra={"enum": ["fixed", "other"]})

    class ConflictingEnum(BaseModel):
        status: Literal[True] = Field(json_schema_extra={"enum": [1]})

    schema = strict_json_schema(CompatibleEnum)
    assert schema["properties"]["status"]["enum"] == ["fixed"]
    with pytest.raises(ValueError, match=r"ConflictingEnum.*'const'.*'enum'.*status"):
        strict_json_schema(ConflictingEnum)


@pytest.mark.parametrize("streaming", [False, True], ids=["get_response", "typed-stream"])
async def test_foundry_accepts_plain_union_as_anyof(route, wire, streaming):
    class TextPayload(BaseModel):
        text: str

    class CountPayload(BaseModel):
        count: int

    class PlainAnswer(BaseModel):
        payload: TextPayload | CountPayload

    info = foundry.AzureFoundryAdapter.create_provider({
        **route, "api_key": "explicit-key",
        "capabilities": {"structured_output": "json_schema", "streaming": True},
    })
    content = '{"payload":{"text":"ready"}}'
    wire.reply["choices"][0]["message"]["content"] = content
    wire.frames = [chunk({"content": content}, reason="stop")]
    try:
        if streaming:
            events = [event async for event in info.adapter.get_streaming_response(
                info.client, info.model, MESSAGES, response_format=PlainAnswer,
            )]
            response = events[-1]
        else:
            response = await info.adapter.get_response(info.client, info.model, MESSAGES, response_format=PlainAnswer)
        assert response.content == content
        [request] = wire.requests
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["payload"]["anyOf"] == [
            {"$ref": "#/$defs/TextPayload"}, {"$ref": "#/$defs/CountPayload"},
        ]
    finally:
        await info.client.close()


@pytest.fixture
def workload_identity_environment(monkeypatch, tmp_path):
    for name in ("IDENTITY_ENDPOINT", "IDENTITY_HEADER", "IDENTITY_SERVER_THUMBPRINT", "MSI_ENDPOINT", "IMDS_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://login.microsoftonline.com")
    monkeypatch.setenv("AZURE_TENANT_ID", "00000000-0000-4000-8000-000000000001")
    monkeypatch.setenv("AZURE_CLIENT_ID", "00000000-0000-4000-8000-000000000002")
    monkeypatch.setenv("AZURE_FEDERATED_TOKEN_FILE", str(tmp_path / "unused-fake-token"))


async def test_foundry_managed_identity_rejects_workload_fallback_at_load(route, workload_identity_environment):
    info = None
    try:
        with pytest.raises(ValueError, match="workload identity.*platform identity.*another"):
            info = foundry.AzureFoundryAdapter.create_provider({**route, "entra_credential": "managed_identity"})
    finally:
        if info is not None:
            await info.client.close()


async def test_foundry_managed_identity_builds_container_apps_platform_credential(
    route, workload_identity_environment, monkeypatch,
):
    from azure.identity.aio import ManagedIdentityCredential
    from azure.identity.aio._credentials.app_service import AppServiceCredential

    monkeypatch.setenv("IDENTITY_ENDPOINT", "http://127.0.0.1:12356/msi/token")
    monkeypatch.setenv("IDENTITY_HEADER", "fake-platform-identity-header")
    info = foundry.AzureFoundryAdapter.create_provider({**route, "entra_credential": "managed_identity"})
    try:
        credential = info.client._credential
        assert isinstance(credential, ManagedIdentityCredential)
        assert isinstance(credential._credential, AppServiceCredential)
    finally:
        await info.client.close()


@pytest.mark.parametrize("model", [
    "gpt-image-1", "gpt-4o-realtime-preview", "gpt-audio-mini", "gpt-4o-transcribe", "gpt-4o-mini-tts",
], ids=["image", "realtime", "audio", "transcribe", "tts"])
async def test_foundry_refuses_specialized_gpt_deployment_models_at_load(route, wire, model):
    info = None
    try:
        with pytest.raises(ValueError, match="deployment_model.*Chat Completions") as caught:
            info = foundry.AzureFoundryAdapter.create_provider({
                **route, "api_key": "explicit-key", "deployment_model": model,
            })
        assert model in str(caught.value)
        assert not wire.requests
    finally:
        if info is not None:
            await info.client.close()
