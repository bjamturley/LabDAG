from __future__ import annotations

import asyncio
import http.client
import socket
import threading
import time
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import labdag as ld
from labdag.graph import Graph
from labdag.plugins.default.networking.http import HTTP, Webhook
from labdag.plugins.default.networking.sockets import TCP, UDP
from labdag.plugins.default.objects import List


@pytest.fixture
def graph():
    errors = []
    graph = Graph(failed=errors.append)
    yield graph
    graph.pause()
    assert not errors


def wait_for(graph: Graph, condition: Callable[[], object]):
    deadline = time.monotonic() + 5
    while not condition():
        graph.flush()
        assert time.monotonic() < deadline
        time.sleep(0.002)


def read_collected(node: ld.Node) -> list:
    """Returns the list that a List node sends."""
    values = node.sent.get("out", [])
    assert isinstance(values, list)
    return values


def send(graph: Graph, node: TCP | UDP, message: str):
    node.message = message
    node.send = False
    node.send = True
    graph.flush()


def test_tcp_client_exchanges_utf8_lines_and_reports_disconnect(graph: Graph):
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(5)
        client = graph.add(TCP)
        client.port, client.enabled = listener.getsockname()[1], True
        lines = graph.add(List)
        graph.connect(client, "out", lines, "append")
        graph.play()
        graph.flush()
        peer, _ = listener.accept()
        with peer:
            wait_for(graph, lambda: client.sent.get("connected"))
            peer.settimeout(5)
            send(graph, client, "READ?")
            with peer.makefile("rb") as stream:
                assert stream.readline() == b"READ?\n"
            peer.sendall(b"21\xc2")
            peer.sendall(b"\xb0C\r\n\nnext\n")
            wait_for(graph, lambda: len(read_collected(lines)) == 3)
            assert read_collected(lines) == ["21°C", "", "next"]
        wait_for(graph, lambda: not client.sent["connected"])


def test_tcp_reports_an_invalid_utf8_line_and_keeps_the_connection(graph: Graph):
    errors = []
    graph.failed = errors.append
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(5)
        client = graph.add(TCP)
        client.port, client.enabled = listener.getsockname()[1], True
        lines = graph.add(List)
        graph.connect(client, "out", lines, "append")
        graph.play()
        graph.flush()
        peer, _ = listener.accept()
        with peer:
            wait_for(graph, lambda: client.sent.get("connected"))
            peer.sendall(b"\xff\nnext\n")
            wait_for(graph, lambda: read_collected(lines) == ["next"])
            assert len(errors) == 1
            assert errors[0].startswith("TCP: 'utf-8' codec can't decode byte 0xff")
            assert client.sent["connected"]


@pytest.mark.parametrize("host", ["", None])
@pytest.mark.parametrize(("mode", "message"), [("Client", "connect to"), ("Listen", "listen on")])
def test_tcp_reports_a_missing_host(graph: Graph, host: str | None, mode: str, message: str):
    errors = []
    graph.failed = errors.append
    node = graph.add(TCP)
    node.mode, node.host, node.port, node.enabled = mode, host, 0 if mode == "Listen" else 9000, True
    graph.play()
    wait_for(graph, lambda: errors)
    assert errors == [f"TCP: Enter the host to {message}."]
    assert not node.sent["connected"]


@pytest.mark.parametrize("host", ["", None])
def test_udp_reports_a_missing_host_and_sends_after_it_returns(graph: Graph, host: str | None):
    errors = []
    graph.failed = errors.append
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind(("127.0.0.1", 0))
        peer.settimeout(5)
        node = graph.add(UDP)
        node.host, node.port, node.enabled = host, peer.getsockname()[1], True
        graph.play()
        send(graph, node, "lost")
        assert errors == ["UDP: Enter the host to send to."]
        node.host = "127.0.0.1"
        send(graph, node, "found")
        assert peer.recv(65535) == b"found"
        assert errors == ["UDP: Enter the host to send to."]


@pytest.mark.parametrize("host", ["", None])
def test_udp_reports_a_missing_local_host(graph: Graph, host: str | None):
    errors = []
    graph.failed = errors.append
    node = graph.add(UDP)
    node.local_host, node.local_port, node.enabled = host, 0, True
    graph.play()
    wait_for(graph, lambda: errors)
    assert errors == ["UDP: Enter the host to listen on."]
    assert node.sent.get("bound_port") is None


def test_tcp_listens_again_after_peer_disconnect_and_graph_pause(graph: Graph):
    node = graph.add(TCP)
    node.mode, node.port, node.format, node.enabled = "Listen", 0, "Hex", True
    graph.play()
    wait_for(graph, lambda: node.sent.get("bound_port"))
    port = node.sent["bound_port"]
    assert isinstance(port, int)
    for chunk in (b"\xff", b"\x00"):
        with socket.create_connection(("127.0.0.1", port), timeout=5) as peer:
            wait_for(graph, lambda: node.sent.get("connected"))
            peer.sendall(chunk)
            wait_for(graph, lambda chunk=chunk: node.sent.get("out") == chunk.hex(" "))
            send(graph, node, "0a ff")
            with peer.makefile("rb") as stream:
                assert stream.read(2) == b"\x0a\xff"
        wait_for(graph, lambda: not node.sent["connected"])
    graph.pause()
    node.port = port
    graph.play()
    graph.flush()
    wait_for(graph, lambda: node.sent.get("bound_port") == port)
    with socket.create_connection(("127.0.0.1", port), timeout=5):
        wait_for(graph, lambda: node.sent["connected"])


def test_graph_can_pause_while_socket_worker_starts(graph: Graph, monkeypatch: pytest.MonkeyPatch):
    starting, release = threading.Event(), threading.Event()

    runner = asyncio.Runner

    @contextmanager
    def slow_runner(loop_factory: Callable[[], asyncio.AbstractEventLoop] | None = None) -> Generator[asyncio.Runner]:
        starting.set()
        assert release.wait(5)
        with runner(loop_factory=loop_factory) as started:
            yield started

    monkeypatch.setattr(asyncio, "Runner", slow_runner)
    node = graph.add(UDP)
    node.enabled = True
    graph.play()
    try:
        graph.flush()
        assert starting.wait(5)
        session = node.session
        assert session is not None
        worker = session.thread
        graph.pause()
    finally:
        release.set()
    worker.join(5)
    assert not worker.is_alive()
    graph.flush()
    assert node.sent["bound_port"] is None


@pytest.mark.parametrize(
    ("message_format", "message", "encoded"),
    [
        ("Text", "ready °", "ready °".encode()),
        ("Hex", "00 ff", b"\x00\xff"),
    ],
)
def test_udp_preserves_datagrams_and_sender(graph: Graph, message_format: str, message: str, encoded: bytes):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind(("127.0.0.1", 0))
        peer.settimeout(5)
        node = graph.add(UDP)
        node.format, node.port, node.enabled = message_format, peer.getsockname()[1], True
        packets = graph.add(List)
        graph.connect(node, "out", packets, "append")
        graph.play()
        send(graph, node, message)
        datagram, address = peer.recvfrom(65535)
        assert datagram == encoded
        peer.sendto(datagram, address)
        peer.sendto(b"", address)
        wait_for(graph, lambda: len(read_collected(packets)) == 2)
        assert read_collected(packets) == [message, ""]
        assert node.sent["bound_port"] == address[1]
        assert (node.sent["sender_host"], node.sent["sender_port"]) == peer.getsockname()


def test_http_and_webhook_exchange_text_headers_and_error_status(graph: Graph):
    listener, request = graph.add(Webhook), graph.add(HTTP)
    listener.port, listener.reply, listener.enabled = 0, "received °", True
    graph.play()
    graph.flush()
    address = f"http://127.0.0.1:{listener.sent['bound_port']}"
    request.method, request.url = "POST", address + "/webhook?rig=3"
    request.authorization = "Bearer test"
    request.headers[0].name, request.headers[0].value = "Content-Type", "application/json"
    request.body = '{"sample":"°"}'
    graph.flush()
    assert "out" not in request.sent
    assert "out" not in listener.sent
    request.send = True
    wait_for(graph, lambda: request.sent.get("received"))
    assert request.sent["status"] == 200
    assert request.sent["out"] == listener.reply
    response_headers = request.sent["response_headers"]
    assert isinstance(response_headers, dict)
    assert response_headers["Content-Type"] == "text/plain; charset=utf-8"
    assert listener.sent["target"] == "/webhook?rig=3"
    assert listener.sent["out"] == request.body
    headers = listener.sent["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == "Bearer test"
    assert headers["Content-Type"] == "application/json"
    (reopened,) = Graph().load(graph.dump([request]), [HTTP])
    assert isinstance(reopened, HTTP)
    assert reopened.authorization == "Bearer test"
    listener.path = "/changed"
    request.send = False
    request.send = True
    wait_for(graph, lambda: request.sent["status"] == 404)
    assert listener.sent["target"] == "/webhook?rig=3"


def test_http_sends_command_snapshots_in_order(graph: Graph):
    commands = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append((self.command, self.path, body))
            reply = (self.command + " °").encode("latin-1")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=iso-8859-1")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(reply)

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = respond

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request, responses = graph.add(HTTP), graph.add(List)
            graph.connect(request, "out", responses, "append")
            graph.play()
            for command in commands:
                request.method = command
                request.url = f"http://127.0.0.1:{server.server_port}/{command}"
                request.body = command if command in ("POST", "PUT", "PATCH") else ""
                request.send = False
                request.send = True
            wait_for(graph, lambda: len(read_collected(responses)) == len(commands))
            assert requests == [
                (command, "/" + command, command.encode() if command in ("POST", "PUT", "PATCH") else b"")
                for command in commands
            ]
            assert read_collected(responses) == ["" if command == "HEAD" else command + " °" for command in commands]
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("lifecycle", ["pause", "remove"])
def test_http_discards_old_response_and_cancels_queued_requests(graph: Graph, lifecycle: str):
    started, release = threading.Event(), threading.Event()
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            started.set()
            release.wait(5)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(self.path.encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = graph.add(HTTP)
            responses = graph.add(List)
            wire = (request, "out", responses, "append")
            graph.connect(*wire)
            base = f"http://127.0.0.1:{server.server_port}"
            request.url = base + "/first"
            graph.play()
            request.send = True
            graph.flush()
            assert started.wait(5)
            request.url = base + "/queued"
            request.send = False
            request.send = True
            graph.flush()
            if lifecycle == "pause":
                graph.pause()
                graph.play()
            else:
                graph.remove(request)
                graph.readmit([request], [wire])
            release.set()
            request.url = base + "/current"
            request.send = False
            request.send = True
            wait_for(graph, lambda: "/current" in read_collected(responses))
            assert read_collected(responses) == ["/current"]
            assert paths == ["/first", "/current"]
        finally:
            release.set()
            server.shutdown()
            thread.join()


def test_webhook_rejects_invalid_body_and_releases_port(graph: Graph):
    node = graph.add(Webhook)
    node.port, node.enabled = 0, True
    graph.play()
    graph.flush()
    port = node.sent["bound_port"]
    assert isinstance(port, int)
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as client:
        client.request("POST", "/webhook", b"\xff")
        with client.getresponse() as response:
            assert response.status == 400
    graph.flush()
    assert "received" not in node.sent
    graph.remove(node)
    with socket.create_server(("127.0.0.1", port)):
        pass
