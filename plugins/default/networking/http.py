"""HTTP requests and incoming webhooks."""

import http.client
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import labdag as ld
from labdag.graph import BACKLOG

from . import port_number, publish

MENU = "networking"
MAX_BODY = 8 * 1024 * 1024


class HTTP(ld.Node):
    """Send an HTTP or HTTPS request on each trigger, in order.

    Enter one header per row. Authorization accepts a complete credential such as
    a Bearer token. The graph saves header rows and clears authorization on reopen.
    Each HTTP response sends its status, headers, and text before received fires.
    """

    method = ld.In(
        ld.Text, "GET", choices=("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")
    )
    url = ld.In(ld.Text)
    headers = ld.Stack(name=ld.In(ld.Text), value=ld.In(ld.Text))
    authorization = ld.In(ld.Text, masked=True, persist=False)
    body = ld.In(ld.Text)
    send = ld.In(ld.Trigger)
    status = ld.Out(ld.Number)
    response_headers = ld.Out(ld.Any)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    def start(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HTTP")
        self.pending = 0

    def update(self, ports):
        if "send" not in ports:
            return
        if self.pending >= BACKLOG:
            raise ValueError("The request queue is full.")
        url = urlsplit(self.url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("Enter an http:// or https:// URL with a host.")
        headers = {row.name.strip(): row.value for row in self.headers if row.name.strip()}
        if self.authorization:
            headers["Authorization"] = self.authorization
        future = self.executor.submit(self.request, self.method, url, headers, self.body.encode())
        self.pending += 1
        future.add_done_callback(partial(self.completed, self.executor))

    @staticmethod
    def request(method, url, headers, body):
        client = (
            http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        )
        connection = client(url.hostname, url.port, timeout=10)
        try:
            target = url.path or "/"
            if url.query:
                target += "?" + url.query
            connection.request(method, target, body=body or None, headers=headers)
            with connection.getresponse() as response:
                data = response.read(MAX_BODY + 1)
                if len(data) > MAX_BODY:
                    raise ValueError("HTTP response exceeds 8 MiB.")
                if response.length:
                    raise ValueError("HTTP response ended before its declared Content-Length.")
                text = data.decode(response.headers.get_content_charset() or "utf-8")
                return response.status, dict(response.headers), text
        finally:
            connection.close()

    def completed(self, executor, future):
        if future.cancelled():
            return
        self.graph.queue(
            partial(self.graph.call, self.deliver, future),
            self,
            active=lambda: self.executor is executor,
        )

    def deliver(self, future):
        self.pending -= 1
        self.status, self.response_headers, self.out = future.result()
        self.received = True

    def stop(self):
        executor, self.executor = self.executor, None
        executor.shutdown(wait=False, cancel_futures=True)


class WebhookHandler(BaseHTTPRequestHandler):
    timeout = 5

    def do_POST(self):
        node = self.server.node
        path, reply = self.server.route
        if self.path.partition("?")[0] != path:
            self.send_error(404)
            return
        if self.headers.get("Transfer-Encoding"):
            self.send_error(501, "Use Content-Length for the webhook body")
            return
        lengths = self.headers.get_all("Content-Length", ["0"])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            self.send_error(400, "Expected one Content-Length")
            return
        try:
            size = int(lengths[0])
            if size > MAX_BODY:
                self.send_error(413)
                return
            data = self.rfile.read(size)
            if len(data) != size:
                self.send_error(400, "Incomplete body")
                return
            body = data.decode(self.headers.get_content_charset() or "utf-8")
        except (ValueError, LookupError):
            self.send_error(400, "Invalid request body or encoding")
            return
        action = partial(
            publish, node, target=self.path, headers=dict(self.headers), out=body, received=True
        )
        if node.server is not self.server or not node.graph.queue(
            action, node, active=lambda: node.server is self.server, block=False
        ):
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


class Webhook(ld.Node):
    """Accept a POST at the configured path and return the reply text with status 200.

    Enable the listener and play the graph. Port zero asks the OS to choose a port.
    Each accepted request sends its target, headers, and body before received fires.
    """

    enabled = ld.In(ld.Bool)
    host = ld.In(ld.Text, "127.0.0.1")
    port = ld.In(ld.Number, 8080)
    path = ld.In(ld.Text, "/webhook")
    reply = ld.In(ld.Text, "OK")
    bound_port = ld.Out(ld.Number)
    target = ld.Out(ld.Text)
    headers = ld.Out(ld.Any)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    server = None

    def start(self):
        self.settings = None
        self.graph.touch(self)

    def update(self, ports):
        settings = (self.host, self.port) if self.enabled else ()
        if self.settings != settings:
            self.stop()
            self.bound_port = None
            self.settings = settings
        if not self.enabled:
            return
        if not self.path.startswith("/") or "?" in self.path or "#" in self.path:
            self.stop()
            self.bound_port = None
            raise ValueError("Enter a path that starts with / and has no query or fragment.")
        route = self.path, self.reply.encode()
        if self.server is None:
            address = self.host, port_number(self.port, local=True)
            self.server = ThreadingHTTPServer(address, WebhookHandler)
            self.server.node = self
            self.server.route = route
            self.thread = threading.Thread(
                target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
            )
            self.thread.start()
            self.bound_port = self.server.server_port
        else:
            self.server.route = route

    def stop(self):
        if self.server is not None:
            server, self.server = self.server, None
            server.shutdown()
            server.server_close()
            self.thread.join()
