"""Bidirectional TCP connections and UDP datagrams."""

from __future__ import annotations

import asyncio
import socket
import ssl
from functools import partial

import labdag as ld

from . import CLIENT_TIMEOUT_SECONDS, to_port_number
from ._sessions import Packet, SocketNode, SocketSession

MENU = "networking"
FORMATS = ("Text", "Hex")
# The most bytes that a Hex TCP node reads into one received value.
TCP_CHUNK_BYTES = 65536
# Bytes in the receive buffer of a UDP node. Every datagram fits, because the UDP length field holds 16 bits.
MAX_DATAGRAM_BYTES = 65535


class TCP(SocketNode[asyncio.StreamWriter]):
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
    format = ld.In(ld.Text, "Text", choices=FORMATS, is_required=True)
    message = ld.In(ld.Text)
    send = ld.In(ld.Trigger)
    connected = ld.Out(ld.Bool)
    bound_port = ld.Out(ld.Number)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    def hidden_ports(self) -> set[str]:
        return {"tls"} if self.mode == "Listen" else set()

    def start(self):
        self.connected = False
        super().start()

    def socket_settings(self) -> tuple:
        return self.mode, self.host, self.port, self.tls and self.mode == "Client", self.format

    def packet(self, session: SocketSession[asyncio.StreamWriter], message: bytes) -> Packet:
        peer = session.link
        if peer is None:
            raise ValueError("Connect to a peer before sending.")
        return partial(self.write, peer, message + b"\n" if self.format == "Text" else message)

    async def write(self, peer: asyncio.StreamWriter, message: bytes):
        peer.write(message)
        await peer.drain()

    async def receive(self, session: SocketSession[asyncio.StreamWriter], settings: tuple) -> None:
        mode, host, port, tls, fmt = settings
        if mode == "Client":
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, to_port_number(port), ssl=ssl.create_default_context() if tls else None),
                timeout=CLIENT_TIMEOUT_SECONDS,
            )
            await self.exchange(session, reader, writer, fmt)
            return
        with socket.create_server((host, to_port_number(port, is_local=True))) as listener:
            listener.setblocking(False)
            listen_port = listener.getsockname()[1]
            session.emit(bound_port=listen_port)
            loop = asyncio.get_running_loop()
            while True:
                peer, _ = await loop.sock_accept(listener)
                reader, writer = await asyncio.open_connection(sock=peer)
                try:
                    await self.exchange(session, reader, writer, fmt, listen_port)
                except (OSError, ValueError) as error:
                    session.fail(error)

    def select_peer(
        self, session: SocketSession[asyncio.StreamWriter], writer: asyncio.StreamWriter | None, bound_port: int | None
    ):
        """Selects the peer for sends on the graph turn that reports the connection."""
        session.link = writer
        self.bound_port = bound_port
        self.connected = writer is not None

    async def exchange(
        self,
        session: SocketSession[asyncio.StreamWriter],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        fmt: str,
        listen_port: int | None = None,
    ):
        try:
            bound_port = writer.get_extra_info("sockname")[1]
            session.post(partial(self.select_peer, session, writer, bound_port))
            while chunk := await (reader.readline() if fmt == "Text" else reader.read(TCP_CHUNK_BYTES)):
                value = chunk.removesuffix(b"\n").removesuffix(b"\r").decode() if fmt == "Text" else chunk.hex(" ")
                session.emit(out=value, received=True)
        finally:
            session.post(partial(self.select_peer, session, None, listen_port))
            writer.close()
            if self.session is not session:
                writer.transport.abort()
            await writer.wait_closed()


class UDP(SocketNode[socket.socket]):
    """Send one datagram per trigger and receive datagrams on the same IPv4 socket.

    Host and port select the destination. Local port zero lets the OS choose a port.
    Text uses UTF-8. Hex preserves every byte.
    """

    KIND = "labdag.udp"
    enabled = ld.In(ld.Bool)
    local_host = ld.In(ld.Text, "0.0.0.0")  # noqa: S104 - UDP binds every interface by default.
    local_port = ld.In(ld.Number, 0)
    host = ld.In(ld.Text, "127.0.0.1")
    port = ld.In(ld.Number, 9000)
    format = ld.In(ld.Text, "Text", choices=FORMATS, is_required=True)
    message = ld.In(ld.Text)
    send = ld.In(ld.Trigger)
    bound_port = ld.Out(ld.Number)
    sender_host = ld.Out(ld.Text)
    sender_port = ld.Out(ld.Number)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    def socket_settings(self) -> tuple:
        return self.local_host, self.local_port, self.format

    def packet(self, session: SocketSession[socket.socket], message: bytes) -> Packet:
        return partial(self.write, session, (self.host, to_port_number(self.port)), message)

    async def write(self, session: SocketSession[socket.socket], address: tuple[str | None, int], message: bytes):
        link = session.link
        if link is None:
            raise ValueError("Bind a local UDP socket before sending.")
        loop = asyncio.get_running_loop()
        addresses = await loop.getaddrinfo(*address, family=socket.AF_INET, type=socket.SOCK_DGRAM)
        *_, destination = addresses[0]
        await loop.sock_sendto(link, message, destination)

    async def receive(self, session: SocketSession[socket.socket], settings: tuple) -> None:
        host, port, fmt = settings
        loop = asyncio.get_running_loop()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as link:
            link.bind((host, to_port_number(port, is_local=True)))
            link.setblocking(False)
            session.link = link
            try:
                session.emit(bound_port=link.getsockname()[1])
                while True:
                    datagram, (sender_host, sender_port) = await loop.sock_recvfrom(link, MAX_DATAGRAM_BYTES)
                    try:
                        value = datagram.decode() if fmt == "Text" else datagram.hex(" ")
                    except UnicodeDecodeError as error:
                        session.fail(error)
                        continue
                    session.emit(sender_host=sender_host, sender_port=sender_port, out=value, received=True)
            finally:
                session.link = None
                session.emit(bound_port=None)
