"""Socket sessions and the base of the nodes that run them."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable
from functools import partial
from queue import Full, Queue
from typing import Generic, TypeVar

import labdag as ld

from . import publish

# Sends one packet on the network loop.
Packet = Callable[[], Awaitable[None]]
# The connected peer of a TCP session or the bound socket of a UDP session.
ConnectionT = TypeVar("ConnectionT")


class SocketSession(Generic[ConnectionT]):
    """Owns the network loop and the socket for one node configuration."""

    def __init__(self, node: SocketNode[ConnectionT], settings: tuple):
        self.node = node
        self.settings = settings
        self.connection: ConnectionT | None = None
        self.outbox: Queue[Packet] = Queue(maxsize=ld.BACKLOG)
        self.wake = asyncio.Event()
        self.lock = threading.Lock()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        try:
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                with self.lock:
                    if self.node.session is not self:
                        return
                    self.loop = loop = runner.get_loop()
                loop.create_task(self.receive())
                loop.create_task(self.send())
                loop.run_forever()
        except Exception as error:  # noqa: BLE001 - Report socket worker failures to the graph.
            self.fail(error)

    async def receive(self):
        try:
            if self.node.session is self:
                await self.node.receive(self, self.settings)
        except Exception as error:  # noqa: BLE001 - Report socket worker failures to the graph.
            self.fail(error)

    def post(self, action: Callable):
        self.node.post(action, is_active=lambda: self.node.session is self)

    def emit(self, **outputs: object):
        self.post(partial(publish, self.node, **outputs))

    def fail(self, error: Exception):
        self.post(partial(self.node.report, error))

    def enqueue(self, packet: Packet):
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
            packet = self.outbox.get_nowait()
            try:
                await packet()
            except Exception as error:  # noqa: BLE001 - Report socket worker failures to the graph.
                self.fail(error)

    def close(self):
        with self.lock:
            if self.loop is None:
                return
            self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


class SocketNode(ld.Node, Generic[ConnectionT]):
    """Runs a socket session while enabled, and starts a new one when its settings change.

    A subclass declares the enabled, format, and message inputs and the bound_port output.
    """

    enabled: ld.In[bool | None]
    format: ld.In[str]
    message: ld.In[str | None]
    bound_port: ld.Out[float]

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.session: SocketSession[ConnectionT] | None = None
        self.settings = None

    def read_socket_settings(self) -> tuple:
        """Returns the settings that the session receives with."""
        raise NotImplementedError

    async def receive(self, session: SocketSession[ConnectionT], settings: tuple):
        """Receives on the network loop until the session closes."""
        raise NotImplementedError

    def make_packet(self, session: SocketSession[ConnectionT], message: bytes) -> Packet:
        """Returns the action that sends the message on the network loop."""
        raise NotImplementedError

    def start(self):
        settings = self.read_socket_settings() if self.enabled else ()
        self.stop()
        self.settings = settings
        self.bound_port = None
        if settings:
            self.session = SocketSession(self, settings)
            self.session.thread.start()

    def update(self, ports: set[str]):
        settings = self.read_socket_settings() if self.enabled else ()
        if self.settings != settings:
            self.graph.call(self.start)
        if "send" in ports:
            session = self.session
            if session is None:
                raise ValueError("Enable the socket before sending.")
            message = self.message or ""
            encoded = bytes.fromhex(message) if self.format == "Hex" else message.encode()
            session.enqueue(self.make_packet(session, encoded))

    def stop(self):
        if self.session is not None:
            session, self.session = self.session, None
            session.close()
