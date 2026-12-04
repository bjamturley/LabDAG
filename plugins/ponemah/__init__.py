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

import logging
import re
import socket
import threading
from functools import partial

import labdag as ld
from plugins.default.networking import port_number

log = logging.getLogger(__name__)

# The seconds that a stream gives Ponemah to accept a connection.
CONNECT = 5
# The longest that a stream waits for bytes before it looks whether it closed, in seconds.
POLL = 0.5
# The seconds from the end of a connection to the next attempt.
RETRY = 2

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
STREAMS = {}
STREAM_LOCK = threading.Lock()


class Stream:
    """The connection to the Ponemah at an address, for the nodes that read it to share.

    A thread of its own keeps the connection open and hands each line to the nodes.
    """

    def __init__(self, address):
        self.address = address
        # Each event stays set for one subscription.
        self.nodes = {}
        self.connected = False
        self.closed = threading.Event()

    def run(self):
        """Connects and reads until the stream closes. Connects again when a connection ends."""
        problem = None
        while not self.closed.is_set():
            try:
                with socket.create_connection(self.address, CONNECT) as link:
                    link.settimeout(POLL)
                    problem = None
                    log.info("Ponemah at %s:%s connected", *self.address)
                    self.tell(True)
                    self.read(link)
            except (OSError, ValueError) as error:
                if str(error) != problem:
                    problem = str(error)
                    log.warning("Ponemah at %s:%s: %s", *self.address, error)
            self.tell(False)
            self.closed.wait(RETRY)

    def tell(self, connected):
        """Records whether the connection is open and has each node show it."""
        with STREAM_LOCK:
            self.connected = connected
            nodes = self.nodes
        for node, active in nodes.items():
            node.graph.queue(
                partial(node.graph.emit, node, "connected", connected), node, active=active.is_set
            )

    def messages(self, link):
        """Yields each message that arrives on a connection, until the stream closes."""
        data = b""
        while not self.closed.is_set():
            try:
                chunk = link.recv(4096)
            except TimeoutError:
                continue
            if not chunk:
                raise ConnectionError("Ponemah closed the connection.")
            data += chunk
            while len(data) >= 2 + (size := int.from_bytes(data[:2], "big")):
                yield data[2 : 2 + size].decode("latin-1")
                data = data[2 + size :]

    def read(self, link):
        """Has each node receive each line that arrives, on the thread of its graph."""
        # The subject, the label, and the parameters of each channel, by its number.
        channels = {}
        for message in self.messages(link):
            kind, _, rest = message.partition(";")
            if kind == "1":
                channel, _, subject, _, label, _, parameters = rest.split(";")
                channels[channel] = subject, label, parameters.split(",")
                log.info(
                    "Ponemah at %s:%s sends %s of %s: %s", *self.address, label, subject, parameters
                )
            elif kind == "2":
                _, channel, values = rest.split(";", 2)
                if channel not in channels:
                    raise ValueError(f"A line names channel {channel}, which has no header.")
                line = *channels[channel], re.split("[;,]", values)
                for node, active in self.nodes.items():
                    node.graph.queue(
                        partial(node.graph.call, node.receive, *line), node, active=active.is_set
                    )


class Ponemah(ld.Node):
    """Sends the values that a channel of Ponemah logs, as they arrive.

    Ponemah serves them at `host` and `port` while its Remote Connection is enabled. The node
    reads the channel whose subject contains `subject` and whose label contains `channel`. Each
    parameter picks one value of the channel, such as Systolic Blood Pressure or Heart Rate, and
    sends that value of each line as a number. `connected` tells whether the
    connection is open. `update` fires after the values of a line.
    """

    host = ld.In(ld.Text, "localhost")
    port = ld.In(ld.Number, 6732.0)
    subject = ld.In(ld.Text)
    channel = ld.In(ld.Text)
    parameters = ld.Stack(
        name=ld.In(ld.Text, "Mean Arterial Pressure", choices=tuple(PARAMETERS)),
        out=ld.Out(ld.Number),
    )
    connected = ld.Out(ld.Bool)
    stream = None

    def __init__(self, graph):
        # The output `update` joins the ports by name, as the attribute of that name on a node
        # is a method.
        update = ld.Out(ld.Trigger)
        update.name = "update"
        self.ports = self.ports | {"update": update}
        super().__init__(graph)

    def update(self, ports=()):
        """Connect on play and follow changes to the address."""
        if self.stream is not None and self.stream.address == (self.host, self.port):
            return
        self.stop()
        try:
            address = self.host, port_number(self.port)
        except ValueError:
            self.connected = False
            raise
        with STREAM_LOCK:
            if address not in STREAMS:
                STREAMS[address] = Stream(address)
            self.stream = stream = STREAMS[address]
            active = threading.Event()
            active.set()
            self.graph.queue(
                partial(self.graph.emit, self, "connected", stream.connected),
                self,
                active=active.is_set,
            )
            stream.nodes = {**stream.nodes, self: active}
            if len(stream.nodes) == 1:
                threading.Thread(target=stream.run, daemon=True).start()

    start = update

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

    def receive(self, subject, label, names, values):
        """Sends the values of a line, if the line comes from the channel that the node reads.

        `names` holds the parameters of the channel, in the order of the values.
        """
        if self.subject not in subject or self.channel not in label:
            return
        if len(values) != len(names):
            raise ValueError(f"{label} sent {len(values)} values for {len(names)} parameters.")
        line = dict(zip(names, values, strict=True))
        chosen = [PARAMETERS[parameter.name] for parameter in self.parameters]
        missing = [name for name in chosen if name not in line]
        if missing:
            raise ValueError(f"{label} has no {', '.join(missing)}. It has {', '.join(names)}.")
        numbers = [float(line[name]) for name in chosen]
        for parameter, number in zip(self.parameters, numbers, strict=True):
            parameter.out = number
        self.graph.emit(self, "update", True)
