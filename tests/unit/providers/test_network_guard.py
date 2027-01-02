"""Exercise the shared guard through transports, resolvers, and sockets."""

import _socket
import asyncio
import ipaddress
import os
import re
import socket
import sys
import urllib.request
from asyncio.proactor_events import _ProactorDatagramTransport
from asyncio.selector_events import _SelectorDatagramTransport
from contextlib import contextmanager
from importlib.util import find_spec
from types import SimpleNamespace

import aiohttp
import httpx
import httpx2
import pytest


UNMOCKED_HOST = "unmocked.example.invalid"
TEST_NET_ADDRESS = "192.0.2.1"
TEST_NET_IPV6_ADDRESS = "2001:db8::1"


@contextmanager
def blocked(operation, host):
    message = (
        rf"test_network_guard\.py::test_.* blocked external network via {re.escape(operation)} "
        rf"for '{re.escape(host)}'\. Install a mock transport\."
    )
    with pytest.raises(pytest.fail.Exception, match=message):
        try:
            yield
        except BaseExceptionGroup as group:
            if len(group.exceptions) != 1:
                raise
            raise group.exceptions[0] from group


@pytest.mark.parametrize("library", [httpx, httpx2], ids=["httpx", "httpx2"])
def test_network_guard_blocks_sync_httpx(library):
    with library.Client(trust_env=False) as client:
        with blocked("socket.getaddrinfo", UNMOCKED_HOST):
            client.get(f"http://{UNMOCKED_HOST}/")


@pytest.mark.parametrize("library", [httpx, httpx2], ids=["httpx", "httpx2"])
async def test_network_guard_blocks_async_httpx(library):
    async with library.AsyncClient(trust_env=False) as client:
        with blocked("socket.getaddrinfo", UNMOCKED_HOST):
            await client.get(f"http://{UNMOCKED_HOST}/")


async def test_network_guard_blocks_aiohttp():
    async with aiohttp.ClientSession(trust_env=False) as client:
        with blocked("socket.getaddrinfo", UNMOCKED_HOST):
            await client.get(f"http://{UNMOCKED_HOST}/")


@pytest.mark.parametrize("library", [httpx, httpx2, aiohttp], ids=["httpx", "httpx2", "aiohttp"])
@pytest.mark.parametrize("host", [TEST_NET_ADDRESS, TEST_NET_IPV6_ADDRESS])
async def test_network_guard_blocks_async_numeric_http(library, host):
    url_host = f"[{host}]" if ":" in host else host
    client_type = aiohttp.ClientSession if library is aiohttp else library.AsyncClient
    async with client_type(trust_env=False) as client:
        with blocked("asyncio.sock_connect", host):
            await client.get(f"http://{url_host}/")


async def test_network_guard_blocks_loop_sock_connect():
    with socket.socket() as sock:
        sock.setblocking(False)
        with blocked("asyncio.sock_connect", TEST_NET_ADDRESS):
            await asyncio.get_running_loop().sock_connect(sock, (TEST_NET_ADDRESS, 443))


async def test_network_guard_permits_loop_sock_connect_to_localhost():
    with socket.socket() as listener, socket.socket() as writer:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        writer.setblocking(False)
        await asyncio.get_running_loop().sock_connect(writer, ("localhost", listener.getsockname()[1]))
        assert writer.getpeername() == listener.getsockname()


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows ProactorEventLoop")
def test_network_guard_blocks_windows_proactor_connect():
    async def connect():
        loop = asyncio.get_running_loop()
        address = (TEST_NET_ADDRESS, 443)
        with socket.socket() as sock:
            sock.setblocking(False)
            with blocked("asyncio.sock_connect", TEST_NET_ADDRESS):
                await loop.sock_connect(sock, address)
            with blocked("asyncio.IocpProactor.connect", TEST_NET_ADDRESS):
                await loop._proactor.connect(sock, address)

    with asyncio.Runner(loop_factory=asyncio.ProactorEventLoop) as runner:
        runner.run(connect())


async def test_network_guard_checks_loop_sock_sendto_destination():
    loop = asyncio.get_running_loop()
    with socket.socket(type=socket.SOCK_DGRAM) as reader, socket.socket(type=socket.SOCK_DGRAM) as writer:
        reader.bind(("127.0.0.1", 0))
        reader.settimeout(1)
        writer.setblocking(False)
        with blocked("asyncio.sock_sendto", TEST_NET_ADDRESS):
            await loop.sock_sendto(writer, b"x", (TEST_NET_ADDRESS, 443))
        assert await loop.sock_sendto(writer, b"x", reader.getsockname()) == 1
        assert reader.recv(1) == b"x"


async def test_network_guard_blocks_datagram_transport_sendto(monkeypatch):
    loop = asyncio.get_running_loop()
    errors = []
    monkeypatch.setattr(loop, "call_exception_handler", errors.append)
    transport, _ = await loop.create_datagram_endpoint(asyncio.DatagramProtocol, local_addr=("127.0.0.1", 0))
    try:
        with blocked("asyncio.DatagramTransport.sendto", TEST_NET_ADDRESS):
            transport.sendto(b"x", (TEST_NET_ADDRESS, 9))
    finally:
        transport.close()
        assert not errors, "Datagram send was reported to the loop exception handler"


def test_network_guard_blocks_supplied_datagram_socket_peer():
    sends = []

    class ProbeSocket(socket.socket):
        def send(self, data, *args):
            sends.append(data)
            return len(data)

        sendto = send

    async def exercise():
        with ProbeSocket(type=socket.SOCK_DGRAM) as sock:
            # Set the UDP peer natively. ProbeSocket intercepts either send path before I/O.
            _socket.socket.connect(sock, (TEST_NET_ADDRESS, 9))
            loop = asyncio.get_running_loop()
            transport, _ = await loop.create_datagram_endpoint(asyncio.DatagramProtocol, sock=sock)
            try:
                with blocked("asyncio.DatagramTransport.sendto", TEST_NET_ADDRESS):
                    transport.sendto(b"x", ("127.0.0.1", 9))
            finally:
                transport.close()
                assert not sends, "Datagram transport reached the socket send path"

    # Use the selector transport on Windows too, where the default is Proactor.
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(exercise())


@pytest.mark.parametrize(
    "transport_type", [_SelectorDatagramTransport, _ProactorDatagramTransport], ids=["selector", "proactor"],
)
def test_network_guard_blocks_connected_datagram_transport_peer(transport_type):
    # Calling sendto on a disconnected stub exercises both class wrappers without native I/O.
    def getpeername():
        raise OSError("socket is disconnected")

    peer = (TEST_NET_ADDRESS, 9)
    extra = {"socket": SimpleNamespace(family=socket.AF_INET, getpeername=getpeername), "peername": peer}
    transport = SimpleNamespace(_address=peer, _conn_lost=1, get_extra_info=extra.get)
    with blocked("asyncio.DatagramTransport.sendto", TEST_NET_ADDRESS):
        transport_type.sendto(transport, b"x")


@pytest.mark.parametrize("connected", [False, True], ids=["unconnected", "connected"])
async def test_network_guard_delivers_loopback_datagrams(connected):
    loop = asyncio.get_running_loop()
    with socket.socket(type=socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.setblocking(False)
        destination = receiver.getsockname()
        endpoints = {"remote_addr": destination} if connected else {"local_addr": ("127.0.0.1", 0)}
        transport, _ = await loop.create_datagram_endpoint(asyncio.DatagramProtocol, **endpoints)
        try:
            transport.sendto(b"x", None if connected else destination)
            data, _ = await asyncio.wait_for(loop.sock_recvfrom(receiver, 1), timeout=1)
            assert data == b"x"
        finally:
            transport.close()


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows ProactorEventLoop")
def test_network_guard_blocks_windows_proactor_sendto():
    async def sendto():
        loop = asyncio.get_running_loop()
        with socket.socket(type=socket.SOCK_DGRAM) as sock:
            sock.setblocking(False)
            with blocked("asyncio.IocpProactor.sendto", TEST_NET_ADDRESS):
                await loop._proactor.sendto(sock, b"x", addr=(TEST_NET_ADDRESS, 443))

    with asyncio.Runner(loop_factory=asyncio.ProactorEventLoop) as runner:
        runner.run(sendto())


@pytest.mark.parametrize("host", [TEST_NET_ADDRESS, TEST_NET_IPV6_ADDRESS])
def test_network_guard_blocks_create_connection(host):
    with blocked("socket.getaddrinfo", host):
        socket.create_connection((host, 443), timeout=1)


@pytest.mark.parametrize("method", ["connect", "connect_ex", "sendto"])
def test_network_guard_blocks_direct_socket_operations(method):
    with socket.socket(type=socket.SOCK_DGRAM) as sock:
        address = (TEST_NET_ADDRESS, 443)
        args = (b"x", address) if method == "sendto" else (address,)
        with blocked(f"socket.{method}", TEST_NET_ADDRESS):
            getattr(sock, method)(*args)


def test_network_guard_blocks_implicit_socket_dns():
    with socket.socket() as sock:
        with blocked("socket.connect", UNMOCKED_HOST):
            sock.connect((UNMOCKED_HOST, 443))


@pytest.mark.parametrize("host", [UNMOCKED_HOST, TEST_NET_ADDRESS])
def test_network_guard_blocks_nonloopback_bind(host):
    with socket.socket() as sock:
        with blocked("socket.bind", host):
            sock.bind((host, 0))


@pytest.mark.parametrize(("family", "host", "bound_host"), [
    (socket.AF_INET, "localhost", "127.0.0.1"),
    (socket.AF_INET, "", "0.0.0.0"),
    (socket.AF_INET, "0.0.0.0", "0.0.0.0"),
    (socket.AF_INET6, "localhost", "::1"),
    (socket.AF_INET6, "::", "::"),
])
def test_network_guard_permits_loopback_and_wildcard_binds(family, host, bound_host):
    if family == socket.AF_INET6 and not socket.has_ipv6:
        pytest.skip("requires IPv6 sockets")
    with socket.socket(family) as sock:
        sock.bind((host, 0))
        assert sock.getsockname()[0] == bound_host


def test_network_guard_blocks_ipv4_mapped_addresses():
    host = "::ffff:127.0.0.1"
    with blocked("socket.getaddrinfo", host):
        socket.getaddrinfo(host, 443)


@pytest.mark.parametrize("method", ["getaddrinfo", "gethostbyname", "gethostbyname_ex"])
def test_network_guard_blocks_nonloopback_dns(method):
    args = (UNMOCKED_HOST, 443) if method == "getaddrinfo" else (UNMOCKED_HOST,)
    with blocked(f"socket.{method}", UNMOCKED_HOST):
        getattr(socket, method)(*args)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.0.0.2", "::1"])
def test_network_guard_resolves_loopback(host):
    records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    addresses = {ipaddress.ip_address(record[4][0]) for record in records}
    assert addresses and all(address.is_loopback for address in addresses)
    if host != "localhost":
        assert addresses == {ipaddress.ip_address(host)}


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_network_guard_resolves_loopback_with_legacy_functions(host):
    assert socket.gethostbyname(host) == "127.0.0.1"
    assert socket.gethostbyname_ex(host) == (host, [], ["127.0.0.1"])


@pytest.mark.parametrize("method", ["gethostbyaddr", "getnameinfo"])
def test_network_guard_blocks_nonloopback_reverse_dns(method):
    args = ((TEST_NET_ADDRESS, 443), 0) if method == "getnameinfo" else (TEST_NET_ADDRESS,)
    with blocked(f"socket.{method}", TEST_NET_ADDRESS):
        getattr(socket, method)(*args)


@pytest.mark.parametrize("address", [("127.0.0.2", 443), ("::1", 443, 0, 0)], ids=["ipv4", "ipv6"])
def test_network_guard_returns_loopback_reverse_dns(address):
    host = address[0]
    assert socket.gethostbyaddr(host) == ("localhost", [], [host])
    assert socket.getnameinfo(address, 0) == ("localhost", "443")
    assert socket.getnameinfo(address, socket.NI_NUMERICHOST | socket.NI_NUMERICSERV) == (host, "443")


def test_network_guard_permits_loopback_round_trip():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(1)
        with socket.create_connection(("localhost", listener.getsockname()[1]), timeout=1) as writer:
            reader, _ = listener.accept()
            with reader:
                reader.settimeout(1)
                writer.sendall(b"x")
                assert reader.recv(1) == b"x"


def test_network_guard_permits_loopback_sendto():
    with socket.socket(type=socket.SOCK_DGRAM) as reader, socket.socket(type=socket.SOCK_DGRAM) as writer:
        reader.bind(("127.0.0.1", 0))
        reader.settimeout(1)
        writer.sendto(b"x", 0, reader.getsockname())
        assert reader.recv(1) == b"x"


@pytest.mark.skipif(not hasattr(socket.socket, "sendmsg"), reason="requires socket.sendmsg")
def test_network_guard_checks_sendmsg_destination():
    with socket.socket(type=socket.SOCK_DGRAM) as reader, socket.socket(type=socket.SOCK_DGRAM) as writer:
        reader.bind(("127.0.0.1", 0))
        reader.settimeout(1)
        with blocked("socket.sendmsg", TEST_NET_ADDRESS):
            writer.sendmsg([b"x"], [], 0, (TEST_NET_ADDRESS, 443))
        assert writer.sendmsg([b"x"], [], 0, reader.getsockname()) == 1
        assert reader.recv(1) == b"x"


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(socket, "AF_UNIX"), reason="requires Unix sockets")
def test_network_guard_permits_unix_sockets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_UNIX) as listener, socket.socket(socket.AF_UNIX) as writer:
        listener.bind("guard.sock")
        listener.listen()
        listener.settimeout(1)
        writer.settimeout(1)
        writer.connect("guard.sock")
        reader, _ = listener.accept()
        with reader:
            reader.settimeout(1)
            writer.sendall(b"x")
            assert reader.recv(1) == b"x"


def test_network_guard_permits_socketpair_fallback():
    if hasattr(socket, "_fallback_socketpair"):
        reader, writer = socket._fallback_socketpair()
        with reader, writer:
            writer.sendall(b"x")
            assert reader.recv(1) == b"x"
    else:
        # Exercise the loopback sequence used by the fallback on older Python.
        with socket.socket() as listener, socket.socket() as writer:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(1)
            writer.settimeout(1)
            writer.connect(listener.getsockname())
            reader, _ = listener.accept()
            with reader:
                reader.settimeout(1)
                writer.sendall(b"x")
                assert reader.recv(1) == b"x"


@pytest.fixture(scope="module", params=["HTTPS_PROXY", "https_proxy", "Https_Proxy", "system"])
def ambient_https_proxy(request):
    """Install a loopback proxy before the function-scoped guard runs."""
    with socket.socket() as listener, pytest.MonkeyPatch.context() as ambient:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.setblocking(False)
        proxy_url = f"http://127.0.0.1:{listener.getsockname()[1]}"

        for name in tuple(os.environ):
            if name.upper() in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}:
                ambient.delenv(name)

        if request.param == "system":
            discovery = {"darwin": "getproxies_macosx_sysconf", "win32": "getproxies_registry"}.get(sys.platform)
            if discovery is None:
                pytest.skip("urllib has no system proxy fallback on this platform")
            ambient.setattr(urllib.request, discovery, lambda: {"https": proxy_url})
        else:
            ambient.setenv(request.param, proxy_url)
        yield listener


def test_network_guard_ignores_ambient_https_proxy(ambient_https_proxy):
    with httpx.Client(timeout=0.25) as client:
        try:
            with blocked("socket.getaddrinfo", UNMOCKED_HOST):
                client.get(f"https://{UNMOCKED_HOST}/")
        finally:
            with pytest.raises(BlockingIOError):
                connection, _ = ambient_https_proxy.accept()
                with connection:
                    pytest.fail("The ambient HTTPS proxy accepted a connection")


@pytest.fixture(scope="module")
def async_resolver_default():
    def unexpected_async_resolver(self, *args, **kwargs):
        pytest.fail("TCPConnector tried to construct the c-ares resolver")

    with pytest.MonkeyPatch.context() as installed:
        installed.setattr(aiohttp.resolver, "DefaultResolver", aiohttp.resolver.AsyncResolver)
        # connector binds its own alias when imported.
        installed.setattr(aiohttp.connector, "DefaultResolver", aiohttp.resolver.DefaultResolver)
        installed.setattr(aiohttp.resolver.AsyncResolver, "__init__", unexpected_async_resolver)
        yield


@pytest.mark.usefixtures("async_resolver_default")
async def test_network_guard_pins_aiohttp_threaded_resolver():
    async with aiohttp.TCPConnector() as connector:
        assert isinstance(connector._resolver, aiohttp.resolver.ThreadedResolver)


@pytest.mark.parametrize("method", ["resolve", "_resolve_with_query"])
async def test_network_guard_blocks_explicit_aiohttp_async_resolver(method):
    calls = []

    async def getaddrinfo(host, **kwargs):
        calls.append(host)
        return SimpleNamespace(nodes=[])

    async def query(host, qtype):
        calls.append(host)
        return []

    stub = SimpleNamespace(_resolver=SimpleNamespace(getaddrinfo=getaddrinfo, query=query))
    with blocked("aiohttp.AsyncResolver.resolve", UNMOCKED_HOST):
        await getattr(aiohttp.resolver.AsyncResolver, method)(stub, UNMOCKED_HOST, 443)
    assert calls == []


async def test_network_guard_permits_explicit_aiohttp_loopback_resolution():
    stub = SimpleNamespace(_loop=asyncio.get_running_loop())
    records = await aiohttp.resolver.AsyncResolver.resolve(stub, "localhost", 443, family=socket.AF_INET)
    assert [record["host"] for record in records] == ["127.0.0.1"]


def test_aiodns_requires_network_guard_review():
    assert find_spec("aiodns") is None, "aiodns is importable. Re-check the network guard before adding it."
