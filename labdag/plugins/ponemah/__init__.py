"""Live values from Ponemah, the acquisition software of DSI, over its Remote Connection.

Ponemah listens on a port and sends messages to the client that connects. Two bytes before each
message hold its length. The fields of a message come between semicolons, and the first one
names its kind:

    1;<channel>;;<subject>;<input>;<label>;<analysis>;<parameter>,<parameter>,...
    2;;<channel>;<value>;<value>;...

A header, of kind 1, gives a channel a number and names the parameters that the channel logs.
Ponemah sends the header of every channel when a client connects. A line, of kind 2, holds one
value for each parameter of its channel. Some versions of Ponemah put commas between the values.
"""

from __future__ import annotations

import logging
import re
import socket
import threading

import labdag as ld
from labdag.plugins.default.networking import to_port_number

log = logging.getLogger(__name__)

# The seconds that a stream gives Ponemah to accept a connection.
CONNECT = 5
# The longest that a stream waits for bytes before it looks whether it closed, in seconds.
POLL = 0.5
# The seconds from the end of a connection to the next attempt.
RETRY = 2
# The most bytes that one read takes from the connection.
RECEIVE_BYTES = 4096
# The bytes before each message that hold its length. The module docstring describes the messages.
LENGTH_BYTES = 2
# The first field of a header and of a line, which names the kind of the message.
HEADER = "1"
LINE = "2"

# The label of each parameter that a node offers, and the name that Ponemah gives it. They are
# the parameters with a number in the lines of a pressure channel of Ponemah 6.70, in order.
PARAMETERS = {
    "Cardiac Cycle Number": "Num",
    "Systolic Blood Pressure": "Sys",
    "Diastolic Blood Pressure": "Dia",
    "Mean Arterial Pressure": "Mean",
    "Pulse Height": "PH",
    "Heart Rate": "HR",
    "Time to Peak": "TTPK",
    "Ejection Time": "ET",
    "Maximum Positive Pressure Derivative": "+dP/dt",
    "Maximum Negative Pressure Derivative": "-dP/dt",
    "Percent Recovery": "%REC",
    "Non-Pulsatile Mean Pressure": "NPMN",
    "Q-A Interval": "Q-A",
    "Respiratory Cycle Number": "RNum",
    "Respiratory Interval": "RInt",
    "Respiratory Rate": "RBpm",
    "Alternate Mean Arterial Pressure": "Mean2",
    "Pulse Transit Time (Systolic)": "PTTs",
    "Pulse Wave Velocity (Systolic)": "PWVs",
    "Pulse Transit Time (End Diastolic)": "PTTed",
    "Pulse Wave Velocity (End Diastolic)": "PWVed",
    "Inter-Beat Interval (Systolic)": "IBIs",
    "Inter-Beat Interval (Maximum Slope)": "IBIms",
    "Inter-Beat Interval (End Diastolic)": "IBIed",
    "Cycle Count": "Count",
}

# The open stream of each address.
STREAMS: dict[tuple[str, int], Stream] = {}
# Guards STREAMS, and the nodes and the connection state of each stream.
STREAM_LOCK = threading.Lock()


class Stream:
    """The connection to the Ponemah at an address. The nodes that read the address share it.

    A thread of its own keeps the connection open and hands each line to the nodes.
    """

    def __init__(self, address: tuple[str, int]):
        self.address = address
        # Each event stays set for one subscription.
        self.nodes: dict[Ponemah, threading.Event] = {}
        self.is_connected = False
        self.closed = threading.Event()

    def run(self):
        """Connects and reads until the stream closes. Connects again when a connection ends."""
        logged_error = None
        while not self.closed.is_set():
            try:
                with socket.create_connection(self.address, CONNECT) as connection:
                    connection.settimeout(POLL)
                    logged_error = None
                    log.info("Ponemah at %s:%s connected", *self.address)
                    self.tell(is_connected=True)
                    self.read(connection)
            except (OSError, ValueError) as error:
                if str(error) != logged_error:
                    logged_error = str(error)
                    log.warning("Ponemah at %s:%s: %s", *self.address, error)
            self.tell(is_connected=False)
            self.closed.wait(RETRY)

    def tell(self, *, is_connected: bool):
        """Records whether the connection is open and has each node show it."""
        with STREAM_LOCK:
            self.is_connected = is_connected
            nodes = self.nodes
        for node, active in nodes.items():
            node.post(node.emit, "connected", is_connected, is_active=active.is_set)

    def receive_messages(self, connection: socket.socket):
        """Yields each message that arrives on a connection, until the stream closes."""
        buffer = b""
        while not self.closed.is_set():
            try:
                chunk = connection.recv(RECEIVE_BYTES)
            except TimeoutError:
                continue
            if not chunk:
                raise ConnectionError("Ponemah closed the connection.")
            buffer += chunk
            while len(buffer) >= LENGTH_BYTES + (size := int.from_bytes(buffer[:LENGTH_BYTES], "big")):
                yield buffer[LENGTH_BYTES : LENGTH_BYTES + size].decode("latin-1")
                buffer = buffer[LENGTH_BYTES + size :]

    def read(self, connection: socket.socket):
        """Has each node receive each line that arrives, on the thread of its graph."""
        # The subject, the label, and the parameters of each channel, by its number.
        channels = {}
        for message in self.receive_messages(connection):
            kind, _, rest = message.partition(";")
            if kind == HEADER:
                channel, _, subject, _, label, _, parameters = rest.split(";")
                channels[channel] = subject, label, parameters.split(",")
                log.info("Ponemah at %s:%s sends %s of %s: %s", *self.address, label, subject, parameters)
            elif kind == LINE:
                _, channel, values = rest.split(";", 2)
                if channel not in channels:
                    raise ValueError(f"A line names channel {channel}, which lacks a header.")
                line = *channels[channel], re.split("[;,]", values)
                for node, active in self.nodes.items():
                    node.post(node.receive, *line, is_active=active.is_set)


class Ponemah(ld.Node):
    """Sends the values that a channel of Ponemah logs, as they arrive.

    Ponemah serves them at `host` and `port` when you enable its Remote Connection. The node
    reads the channel whose subject contains `subject` and whose label contains `channel`. Each
    parameter picks one value of the channel, such as Systolic Blood Pressure or Heart Rate, and
    sends that value of each line as a number. `connected` tells whether the
    connection is open. `received` fires after the values of a line.
    """

    KIND = "labdag.ponemah.stream"
    host = ld.In(ld.Text, "localhost")
    port = ld.In(ld.Number, 6732.0)
    subject = ld.In(ld.Text)
    channel = ld.In(ld.Text)
    parameters = ld.Stack(
        name=ld.In(ld.Text, "Mean Arterial Pressure", choices=tuple(PARAMETERS)),
        out=ld.Out(ld.Number),
    )
    connected = ld.Out(ld.Bool)
    received = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.stream: Stream | None = None
        self.address = None

    def start(self):
        """Joins the shared stream of the address."""
        self.stop()
        self.address = self.host, self.port
        try:
            if self.host is None:
                raise ValueError("Enter the host of the computer that runs Ponemah.")
            address = self.host, to_port_number(self.port)
        except ValueError:
            self.connected = False
            raise
        with STREAM_LOCK:
            if address not in STREAMS:
                STREAMS[address] = Stream(address)
            self.stream = stream = STREAMS[address]
            active = threading.Event()
            active.set()
            self.post(self.emit, "connected", stream.is_connected, is_active=active.is_set)
            stream.nodes = {**stream.nodes, self: active}
            if len(stream.nodes) == 1:
                threading.Thread(target=stream.run, daemon=True).start()

    def update(self, _ports: set[str]):
        if self.address != (self.host, self.port):
            self.graph.call(self.start)

    def stop(self):
        with STREAM_LOCK:
            stream = self.stream
            if stream is not None:
                nodes = stream.nodes.copy()
                nodes.pop(self).clear()
                stream.nodes = nodes
                if not stream.nodes:
                    stream.closed.set()
                    del STREAMS[stream.address]
                self.stream = None

    def receive(self, subject: str, label: str, names: list[str], values: list[str]):
        """Sends the values of a line, if the line comes from the channel that the node reads.

        `names` holds the parameters of the channel, in the order of the values.
        """
        if self.subject is None or self.channel is None or self.subject not in subject or self.channel not in label:
            return
        if len(values) != len(names):
            raise ValueError(f"{label} sent {len(values)} values for {len(names)} parameters.")
        line = dict(zip(names, values, strict=True))
        # A row without a parameter sends nothing.
        chosen = [(row, PARAMETERS[row.name]) for row in self.parameters if isinstance(row.name, str)]
        missing = [name for _, name in chosen if name not in line]
        if missing:
            raise ValueError(f"{label} has no {', '.join(missing)}. It has {', '.join(names)}.")
        numbers = [float(line[name]) for _, name in chosen]
        for (row, _), number in zip(chosen, numbers, strict=True):
            row.out = number
        self.received = True
