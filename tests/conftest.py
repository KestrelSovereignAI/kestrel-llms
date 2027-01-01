"""Keep provider tests on loopback or their mock transports."""

import ipaddress
import socket

import pytest


@pytest.fixture(autouse=True)
def block_external_network(monkeypatch, request):
    def blocked(operation, host):
        pytest.fail(
            f"{request.node.nodeid} blocked external network via {operation} for {host!r}. "
            "Install a mock transport.",
            pytrace=False,
        )

    def loopback_host(host, operation, *, allow_localhost=False):
        name = host.decode("ascii", errors="backslashreplace") if isinstance(host, bytes) else host
        if isinstance(name, str):
            if allow_localhost and name.lower() in {"localhost", "localhost."}:
                return "localhost"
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

    def check_destination(sock, method, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            if not isinstance(address, tuple) or not address:
                blocked(f"socket.{method}", address)
            loopback_host(address[0], f"socket.{method}")

    def guard_socket_operation(method):
        operation = getattr(socket.socket, method)

        def guarded(sock, *args):
            if args:
                check_destination(sock, method, args[-1])
            return operation(sock, *args)

        return guarded

    for method in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, method, guard_socket_operation(method))

    if hasattr(socket.socket, "sendmsg"):
        native_sendmsg = socket.socket.sendmsg

        def sendmsg(sock, buffers, ancdata=(), flags=0, address=None, /):
            if address is not None:
                check_destination(sock, "sendmsg", address)
            return native_sendmsg(sock, buffers, ancdata, flags, address)

        monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
    monkeypatch.setattr(socket, "gethostbyname_ex", gethostbyname_ex)
