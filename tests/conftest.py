"""Keep provider tests on loopback or their mock transports."""

import ipaddress
import os
import socket
import sys
import urllib.request
from asyncio.proactor_events import BaseProactorEventLoop, _ProactorDatagramTransport
from asyncio.selector_events import BaseSelectorEventLoop, _SelectorDatagramTransport

import pytest

if sys.platform == "win32":
    from asyncio.windows_events import IocpProactor


@pytest.fixture(autouse=True)
def block_external_network(monkeypatch, request):
    for variable in tuple(os.environ):
        if variable.upper() in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}:
            monkeypatch.delenv(variable, raising=False)

    # urllib falls back to system proxies on macOS and Windows after clearing the environment.
    for discovery in ("getproxies_macosx_sysconf", "getproxies_registry"):
        if hasattr(urllib.request, discovery):
            monkeypatch.setattr(urllib.request, discovery, dict)

    def blocked(operation, host):
        pytest.fail(
            f"{request.node.nodeid} blocked external network via {operation} for {host!r}. "
            "Install a mock transport.",
            pytrace=False,
        )

    def loopback_host(host, operation, *, allow_localhost=False, allow_wildcard=False):
        name = host.decode("ascii", errors="backslashreplace") if isinstance(host, bytes) else host
        if isinstance(name, str):
            if allow_localhost and name.lower() in {"localhost", "localhost."}:
                return "localhost"
            if allow_wildcard and name in {"", "0.0.0.0", "::"}:
                return name
            try:
                address = ipaddress.ip_address(name)
                if (address.version == 4 and address.is_loopback) or address == ipaddress.IPv6Address("::1"):
                    return name
            except ValueError:
                pass
        blocked(operation, name)

    native_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        name = loopback_host(host, "socket.getaddrinfo", allow_localhost=True)

        def resolve(address, address_family):
            return native_getaddrinfo(
                address, port, address_family, type, proto, flags | socket.AI_NUMERICHOST,
            )

        if name != "localhost":
            return resolve(name, family)
        if flags & socket.AI_NUMERICHOST:
            raise socket.gaierror(socket.EAI_NONAME, "localhost is not a numeric address")

        # Resolve localhost ourselves so even this name never reaches DNS.
        if family != socket.AF_UNSPEC:
            return resolve("::1" if family == socket.AF_INET6 else "127.0.0.1", family)
        try:
            ipv6 = resolve("::1", socket.AF_INET6)
        except socket.gaierror:
            ipv6 = []
        try:
            return resolve("127.0.0.1", socket.AF_INET) + ipv6
        except socket.gaierror:
            if not ipv6:
                raise
            return ipv6

    def resolve_ipv4(host, operation):
        name = loopback_host(host, operation, allow_localhost=True)
        address = "127.0.0.1" if name == "localhost" else name
        records = native_getaddrinfo(address, None, socket.AF_INET, flags=socket.AI_NUMERICHOST)
        return name, records[0][4][0]

    def gethostbyname(host):
        return resolve_ipv4(host, "socket.gethostbyname")[1]

    def gethostbyname_ex(host):
        name, address = resolve_ipv4(host, "socket.gethostbyname_ex")
        return name, [], [address]

    def gethostbyaddr(host):
        name = loopback_host(host, "socket.gethostbyaddr", allow_localhost=True)
        address = "127.0.0.1" if name == "localhost" else name
        return "localhost", [], [address]

    def getnameinfo(sockaddr, flags):
        if not isinstance(sockaddr, tuple) or len(sockaddr) not in (2, 3, 4):
            blocked("socket.getnameinfo", sockaddr)
        host = loopback_host(sockaddr[0], "socket.getnameinfo")
        name = host if flags & socket.NI_NUMERICHOST else "localhost"
        return name, str(sockaddr[1])

    def check_socket_address(sock, operation, address, *, allow_localhost=False, allow_wildcard=False):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            if not isinstance(address, tuple) or not address:
                blocked(operation, address)
            name = loopback_host(
                address[0], operation, allow_localhost=allow_localhost, allow_wildcard=allow_wildcard,
            )
            if name == "localhost":
                host = "::1" if sock.family == socket.AF_INET6 else "127.0.0.1"
                return (host, *address[1:])
        return address

    def guard_socket_operation(method):
        operation = getattr(socket.socket, method)

        def guarded(sock, *args):
            if args:
                check_socket_address(sock, f"socket.{method}", args[-1])
            return operation(sock, *args)

        return guarded

    for method in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, method, guard_socket_operation(method))

    native_bind = socket.socket.bind

    def bind(sock, address, /):
        address = check_socket_address(sock, "socket.bind", address, allow_localhost=True, allow_wildcard=True)
        return native_bind(sock, address)

    monkeypatch.setattr(socket.socket, "bind", bind)

    if hasattr(socket.socket, "sendmsg"):
        native_sendmsg = socket.socket.sendmsg

        def sendmsg(sock, buffers, ancdata=(), flags=0, address=None, /):
            if address is not None:
                check_socket_address(sock, "socket.sendmsg", address)
            return native_sendmsg(sock, buffers, ancdata, flags, address)

        monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)

    def guard_loop_operations(loop_type):
        native_sock_connect = loop_type.sock_connect
        native_sock_sendto = loop_type.sock_sendto

        async def sock_connect(loop, sock, address):
            address = check_socket_address(sock, "asyncio.sock_connect", address, allow_localhost=True)
            return await native_sock_connect(loop, sock, address)

        async def sock_sendto(loop, sock, data, address):
            check_socket_address(sock, "asyncio.sock_sendto", address)
            return await native_sock_sendto(loop, sock, data, address)

        monkeypatch.setattr(loop_type, "sock_connect", sock_connect)
        monkeypatch.setattr(loop_type, "sock_sendto", sock_sendto)

    for loop_type in (BaseSelectorEventLoop, BaseProactorEventLoop):
        guard_loop_operations(loop_type)

    def guard_datagram_transport(transport_type):
        native_sendto = transport_type.sendto

        def sendto(transport, data, addr=None):
            sock = transport.get_extra_info("socket")
            try:
                peer = sock.getpeername()
            except OSError:
                peer = None
            if peer is not None:
                check_socket_address(sock, "asyncio.DatagramTransport.sendto", peer)

            destination = addr if addr is not None else transport._address or transport.get_extra_info("peername")
            if destination is not None and destination != peer:
                check_socket_address(sock, "asyncio.DatagramTransport.sendto", destination)
            return native_sendto(transport, data, addr)

        monkeypatch.setattr(transport_type, "sendto", sendto)

    guard_datagram_transport(_SelectorDatagramTransport)
    guard_datagram_transport(_ProactorDatagramTransport)

    if sys.platform == "win32":
        native_proactor_connect = IocpProactor.connect
        native_proactor_sendto = IocpProactor.sendto

        def proactor_connect(proactor, conn, address):
            check_socket_address(conn, "asyncio.IocpProactor.connect", address)
            return native_proactor_connect(proactor, conn, address)

        def proactor_sendto(proactor, conn, buf, flags=0, addr=None):
            if addr is not None:
                check_socket_address(conn, "asyncio.IocpProactor.sendto", addr)
            return native_proactor_sendto(proactor, conn, buf, flags, addr)

        monkeypatch.setattr(IocpProactor, "connect", proactor_connect)
        monkeypatch.setattr(IocpProactor, "sendto", proactor_sendto)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
    monkeypatch.setattr(socket, "gethostbyname_ex", gethostbyname_ex)
    monkeypatch.setattr(socket, "gethostbyaddr", gethostbyaddr)
    monkeypatch.setattr(socket, "getnameinfo", getnameinfo)

    try:
        from aiohttp import connector, resolver
    except ModuleNotFoundError as exc:
        if exc.name != "aiohttp":
            raise
        return

    monkeypatch.setattr(connector, "DefaultResolver", resolver.ThreadedResolver)

    async def resolve_without_cares(self, host, port=0, family=socket.AF_INET):
        loopback_host(host, "aiohttp.AsyncResolver.resolve", allow_localhost=True)
        return await resolver.ThreadedResolver(loop=self._loop).resolve(host, port, family)

    monkeypatch.setattr(resolver.AsyncResolver, "resolve", resolve_without_cares)
    # AsyncResolver can assign this fallback directly to an instance's resolve method.
    monkeypatch.setattr(resolver.AsyncResolver, "_resolve_with_query", resolve_without_cares)
