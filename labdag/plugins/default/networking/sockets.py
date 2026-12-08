"""Bidirectional TCP connections and UDP datagrams."""

from __future__ import annotations

import asyncio
import socket
import ssl
import threading
from collections.abc import Callable
from functools import partial
from queue import Full, Queue

import labdag as ld

from . import CLIENT_TIMEOUT_SECONDS, port_number, publish

MENU = "networking"
FORMATS = ("Text", "Hex")


class SocketSession:
    """Owns the network loop and the socket for one node configuration."""

    def __init__(self, node: TCP | UDP, settings: tuple):
        self.node = node
        self.settings = settings
        self.link = None
        self.outbox = Queue(maxsize=ld.BACKLOG)
        self.wake = asyncio.Event()
        self.lock = threading.Lock()
        self.loop = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        try:
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                with self.lock:
                    if self.node.session is not self:
                        return
                    self.loop = runner.get_loop()
                self.loop.create_task(self.receive())
                self.loop.create_task(self.send())
                self.loop.run_forever()
        except Exception as error:  # noqa: BLE001 - Report socket worker failures to the graph.
            self.fail(error)

    async def receive(self):
        try:
            if self.node.session is self:
                await self.node.receive(self, *self.settings)
        except Exception as error:  # noqa: BLE001 - Report socket worker failures to the graph.
            self.fail(error)

    def queue(self, action: Callable):
        self.node.post(action, active=lambda: self.node.session is self)

    def emit(self, **outputs: object):
        self.queue(partial(publish, self.node, **outputs))

    def fail(self, error: Exception):
        self.queue(partial(self.node.report, error))

    def enqueue(self, packet: tuple):
        try:
            self.outbox.put_nowait(packet)
        except Full:
            raise ValueError("The send queue is full.") from None
        with self.lock:
            if self.loop is not None:
                self.loop.call_soon_threadsafe(self.wake.set)

    async def send(self):
        while self.node.session is self:
            if self.outbox.empty():
                await self.wake.wait()
                self.wake.clear()
                continue
            peer, data = self.outbox.get_nowait()
            try:
                await self.node.write(self, peer, data)
            except Exception as error:  # noqa: BLE001 - Report socket worker failures to the graph.
                self.fail(error)

    def close(self):
        with self.lock:
            if self.loop is None:
                return
            self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


class SocketNode:
    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.session = None
        self.settings = None

    def start(self):
        settings = self.socket_settings() if self.enabled else ()
        self.stop()
        self.settings = settings
        self.bound_port = None
        if "connected" in self.outputs:
            self.connected = False
        if settings:
            self.session = SocketSession(self, settings)
            self.session.thread.start()

    def update(self, ports: set[str]):
        settings = self.socket_settings() if self.enabled else ()
        if self.settings != settings:
            self.graph.call(self.start)
        if "send" in ports:
            if self.session is None:
                raise ValueError("Enable the socket before sending.")
            data = bytes.fromhex(self.payload) if self.format == "Hex" else self.payload.encode()
            self.session.enqueue(self.packet(data))

    def stop(self):
        if self.session is not None:
            session, self.session = self.session, None
            session.close()


class TCP(SocketNode, ld.Node):
    """Connect to a TCP device or listen for one client at a time.

    Text sends UTF-8 lines with LF and accepts LF or CRLF. Hex sends exact bytes and
    receives stream chunks. Client TLS checks the server certificate and hostname.
    Fire send after connected turns true.
    """

    KIND = "labdag.tcp"
    enabled = ld.In(ld.Bool)
    mode = ld.In(ld.Text, "Client", choices=("Client", "Listen"))
    host = ld.In(ld.Text, "127.0.0.1")
    port = ld.In(ld.Number, 9000)
    tls = ld.In(ld.Bool)
    format = ld.In(ld.Text, "Text", choices=FORMATS)
    payload = ld.In(ld.Text)
    send = ld.In(ld.Trigger)
    connected = ld.Out(ld.Bool)
    bound_port = ld.Out(ld.Number)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    def hidden_ports(self):
        return {"tls"} if self.mode == "Listen" else set()

    def socket_settings(self):
        return self.mode, self.host, self.port, self.tls and self.mode == "Client", self.format

    def packet(self, data: bytes):
        peer = self.session.link
        if peer is None:
            raise ValueError("Connect to a peer before sending.")
        return peer, data + b"\n" if self.format == "Text" else data

    async def write(self, _session: SocketSession, peer: asyncio.StreamWriter, data: bytes):
        peer.write(data)
        await peer.drain()

    async def receive(self, session: SocketSession, mode: str, host: str, port: int, tls: bool, fmt: str):  # noqa: FBT001 - The socket session unpacks the connection settings.
        if mode == "Client":
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port_number(port), ssl=ssl.create_default_context() if tls else None),
                timeout=CLIENT_TIMEOUT_SECONDS,
            )
            await self.exchange(session, reader, writer, fmt)
            return
        with socket.create_server((host, port_number(port, local=True))) as listener:
            listener.setblocking(False)  # noqa: FBT003 - socket.setblocking takes a positional flag.
            listen_port = listener.getsockname()[1]
            session.emit(bound_port=listen_port)
            while True:
                peer, _ = await session.loop.sock_accept(listener)
                reader, writer = await asyncio.open_connection(sock=peer)
                try:
                    await self.exchange(session, reader, writer, fmt, listen_port)
                except (OSError, ValueError) as error:
                    session.fail(error)

    def connection(self, session: SocketSession, writer: asyncio.StreamWriter, port: int):
        """Select the peer for sends on the graph turn that reports the connection."""
        session.link = writer
        self.bound_port = port
        self.connected = writer is not None

    async def exchange(
        self,
        session: SocketSession,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        fmt: str,
        listen_port: int | None = None,
    ):
        try:
            port = writer.get_extra_info("sockname")[1]
            session.queue(partial(self.connection, session, writer, port))
            while data := await (reader.readline() if fmt == "Text" else reader.read(65536)):
                value = data.removesuffix(b"\n").removesuffix(b"\r").decode() if fmt == "Text" else data.hex(" ")
                session.emit(out=value, received=True)
        finally:
            session.queue(partial(self.connection, session, None, listen_port))
            writer.close()
            if self.session is not session:
                writer.transport.abort()
            await writer.wait_closed()


class UDP(SocketNode, ld.Node):
    """Send one datagram per trigger and receive datagrams on the same IPv4 socket.

    Host and port select the destination. Local port zero lets the OS choose a port.
    Text uses UTF-8. Hex preserves every byte.
    """

    KIND = "labdag.udp"
    enabled = ld.In(ld.Bool)
    local_host = ld.In(ld.Text, "0.0.0.0")  # noqa: S104 - The UDP input listens on the configured interfaces.
    local_port = ld.In(ld.Number, 0)
    host = ld.In(ld.Text, "127.0.0.1")
    port = ld.In(ld.Number, 9000)
    format = ld.In(ld.Text, "Text", choices=FORMATS)
    payload = ld.In(ld.Text)
    send = ld.In(ld.Trigger)
    bound_port = ld.Out(ld.Number)
    sender_host = ld.Out(ld.Text)
    sender_port = ld.Out(ld.Number)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    def socket_settings(self):
        return self.local_host, self.local_port, self.format

    def packet(self, data: bytes):
        return (self.host, port_number(self.port)), data

    async def write(self, session: SocketSession, address: tuple[str, int], data: bytes):
        if session.link is None:
            raise ValueError("Bind a local UDP socket before sending.")
        addresses = await session.loop.getaddrinfo(*address, family=socket.AF_INET, type=socket.SOCK_DGRAM)
        await session.loop.sock_sendto(session.link, data, addresses[0][4])

    async def receive(self, session: SocketSession, host: str, port: int, fmt: str):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as link:
            link.bind((host, port_number(port, local=True)))
            link.setblocking(False)  # noqa: FBT003 - asyncio requires a nonblocking socket.
            session.link = link
            try:
                session.emit(bound_port=link.getsockname()[1])
                while True:
                    data, (sender, port) = await session.loop.sock_recvfrom(link, 65535)
                    try:
                        value = data.decode() if fmt == "Text" else data.hex(" ")
                    except UnicodeDecodeError as error:
                        session.fail(error)
                        continue
                    session.emit(sender_host=sender, sender_port=port, out=value, received=True)
            finally:
                session.link = None
                session.emit(bound_port=None)
