"""HTTP requests and incoming webhooks."""

from __future__ import annotations

import http.client
import threading
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast
from urllib.parse import SplitResult, urlsplit

import labdag as ld

from . import CLIENT_TIMEOUT_SECONDS, publish, to_port_number

MENU = "networking"
# The largest body, in MiB, of an HTTP response or a webhook request.
MAX_BODY_MIB = 8
MAX_BODY = MAX_BODY_MIB * 2**20
# Seconds that the webhook waits on a silent client before it closes the connection.
WEBHOOK_TIMEOUT_SECONDS = 5
# Seconds between the checks of a webhook server for a shutdown request.
SHUTDOWN_POLL_SECONDS = 0.05


class HTTP(ld.Node):
    """Send an HTTP or HTTPS request on each trigger, in order.

    Enter one header per row. Authorization accepts a complete credential such as
    a Bearer token. The graph file stores authorization as plain text.
    Each HTTP response sends its status, headers, and text before received fires.
    """

    KIND = "labdag.http"
    method = ld.In(
        ld.Text, "GET", choices=("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"), is_required=True
    )
    url = ld.In(ld.Text)
    headers = ld.Stack(name=ld.In(ld.Text), value=ld.In(ld.Text))
    authorization = ld.In(ld.Text)
    body = ld.In(ld.Text, is_multiline=True)
    send = ld.In(ld.Trigger)
    status = ld.Out(ld.Number, place="top")
    response_headers = ld.Out(ld.Record)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    def update(self, ports: set[str]):
        if "send" not in ports:
            return
        url = urlsplit(self.url or "")
        host = url.hostname
        if url.scheme not in ("http", "https") or not host:
            raise ValueError("Enter an http:// or https:// URL with a host.")
        headers = {}
        for entry in self.headers:
            name, value = entry.name, entry.value
            if isinstance(name, str) and name.strip():
                headers[name.strip()] = value if isinstance(value, str) else ""
        if self.authorization:
            headers["Authorization"] = self.authorization
        request = partial(self.send_request, self.method, host, url, headers, (self.body or "").encode())
        self.run_in_background(request, self.deliver)

    @staticmethod
    def send_request(
        method: str, host: str, url: SplitResult, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], str]:
        client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        connection = client(host, url.port, timeout=CLIENT_TIMEOUT_SECONDS)
        try:
            target = url.path or "/"
            if url.query:
                target += "?" + url.query
            connection.request(method, target, body=body or None, headers=headers)
            with connection.getresponse() as response:
                content = response.read(MAX_BODY + 1)
                if len(content) > MAX_BODY:
                    raise ValueError(f"HTTP response exceeds {MAX_BODY_MIB} MiB.")
                if response.length:
                    raise ValueError("HTTP response ended before its declared Content-Length.")
                text = content.decode(response.headers.get_content_charset() or "utf-8")
                return response.status, dict(response.headers), text
        finally:
            connection.close()

    def deliver(self, response: tuple[int, dict[str, str], str]):
        self.status, self.response_headers, self.out = response
        self.received = True


class WebhookHandler(BaseHTTPRequestHandler):
    timeout = WEBHOOK_TIMEOUT_SECONDS

    def do_POST(self):
        # Only a WebhookServer serves this handler.
        server = cast("WebhookServer", self.server)
        node = server.node
        path, reply = server.route
        if self.path.partition("?")[0] != path:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.headers.get("Transfer-Encoding"):
            self.send_error(HTTPStatus.NOT_IMPLEMENTED, "Use Content-Length for the webhook body")
            return
        lengths = self.headers.get_all("Content-Length", ["0"])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            self.send_error(HTTPStatus.BAD_REQUEST, "Expected one Content-Length")
            return
        size = int(lengths[0])
        if size > MAX_BODY:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        content = self.rfile.read(size)
        if len(content) != size:
            self.send_error(HTTPStatus.BAD_REQUEST, "Incomplete body")
            return
        try:
            body = content.decode(self.headers.get_content_charset() or "utf-8")
        except (ValueError, LookupError):
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid request body or encoding")
            return
        action = partial(publish, node, target=self.path, headers=dict(self.headers), out=body, received=True)
        if node.server is not self.server or not node.post(
            action, is_active=lambda: node.server is self.server, should_block=False
        ):
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


class WebhookServer(ThreadingHTTPServer):
    """Serves the webhook of a node on its own threads."""

    def __init__(self, address: tuple[str, int], node: Webhook, route: tuple[str, bytes]):
        super().__init__(address, WebhookHandler)
        self.node = node
        # The path that the webhook accepts and the reply that it sends.
        self.route = route
        self.thread = threading.Thread(
            target=self.serve_forever, kwargs={"poll_interval": SHUTDOWN_POLL_SECONDS}, daemon=True
        )


class Webhook(ld.Node):
    """Accept a POST at the configured path and return the reply text with status 200.

    Enable the listener and play the graph. Port zero asks the OS to choose a port.
    Each accepted request sends its target, headers, and body before received fires.
    """

    KIND = "labdag.webhook"
    enabled = ld.In(ld.Bool)
    host = ld.In(ld.Text, "127.0.0.1")
    port = ld.In(ld.Number, 8080)
    path = ld.In(ld.Text, "/webhook")
    reply = ld.In(ld.Text, "OK")
    bound_port = ld.Out(ld.Number)
    target = ld.Out(ld.Text)
    headers = ld.Out(ld.Record)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.server: WebhookServer | None = None
        self.settings = None

    def start(self):
        settings = (self.host, self.port) if self.enabled else ()
        if self.settings != settings:
            self.stop()
            self.bound_port = None
            self.settings = settings
        if not self.enabled:
            return
        path = self.path
        if not path or not path.startswith("/") or "?" in path or "#" in path:
            self.stop()
            self.bound_port = None
            raise ValueError("Enter a path that starts with / and has no query or fragment.")
        route = path, (self.reply or "").encode()
        if self.server is None:
            if not self.host:
                raise ValueError("Enter the host to listen on.")
            self.server = WebhookServer((self.host, to_port_number(self.port, is_local=True)), self, route)
            self.server.thread.start()
            self.bound_port = self.server.server_port
        else:
            self.server.route = route

    def update(self, ports: set[str]):
        if ports & {"host", "port", "enabled", "path", "reply"}:
            self.graph.call(self.start)

    def stop(self):
        self.settings = None
        if self.server is not None:
            server, self.server = self.server, None
            server.shutdown()
            server.server_close()
            server.thread.join()
