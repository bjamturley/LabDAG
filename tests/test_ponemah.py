import socket
import sys
import time
from collections.abc import Callable
from unittest.mock import Mock

import pytest

import labdag as ld
from labdag.graph import Graph
from labdag.loader import load
from labdag.plugins.ponemah import PARAMETERS, Ponemah, Stream

assert load()["ponemah"] == [Ponemah]
# The label of each parameter that a node offers, by the name that Ponemah gives it.
LABELS = {name: label for label, name in PARAMETERS.items()}

# The header and the line that the technical note of DSI documents, with their lengths.
NOTE = {
    "1;1;;C;11;Impedanc;PAF;ElapsedTime,RealTime,Num,PIF,PEF,TV,MV,BPM,IT,ET,TT,AT,CaRaw,Phase,dT,Penh,RT,TVe": 104,
    "2;;1;0000:00:03.542;12/22/2009 14:28:25;2;14.35;14.35;9.13;274;30;1000;1000;2000;0;0;0;0;0.61;620;9.14": 102,
}
# A header and a line that Ponemah 5.20 sent, with their lengths.
COMMAS = {
    "1;0;;A;1;CHN1;RAW;ElapsedTime,RealTime,Num,Mean,RMax,RMin,Period,BPM,Area,TA,NPMN": 81,
    "2;;0;0000:00:15.0,10/27/2016 07:45:59,14,0.58,2.74,-1.83,1000.0,60,0.58,0.58,0.58": 81,
}
# The parameters of a pressure channel in a header that Ponemah 6.70 sent.
PRESSURE = (
    "ElapsedTime,RealTime,Event,Num,Sys,Dia,Mean,PH,HR,TTPK,ET,+dP/dt,-dP/dt,%REC,NPMN,Q-A,RNum,"
    "RInt,RBpm,Mean2,PTTs,PWVs,PTTed,PWVed,IBIs,IBIms,IBIed,Count"
)


def encode_messages(*messages: str) -> bytes:
    """Writes messages as Ponemah sends them: each after its length in two bytes."""
    return b"".join(len(message).to_bytes(2, "big") + message.encode() for message in messages)


def make_header(channel: int, subject: str | int) -> str:
    return f"1;{channel};;HD-X11 ({subject});1;Pressure;BP;{PRESSURE}"


def make_line(channel: int, **values: object) -> str:
    """Writes a line of a pressure channel. A parameter without a value gets a zero."""
    start = {"ElapsedTime": "0000:00:15.0", "RealTime": "08/19/2026 18:04:51", "Event": ""}
    filled = start | {name: str(value) for name, value in values.items()}
    return f"2;;{channel};" + ";".join(filled.get(name, "0") for name in PRESSURE.split(","))


class Counter(ld.Node):
    trigger = ld.In(ld.Trigger)
    count = 0

    def update(self, ports: set[str]):
        self.count += "trigger" in ports


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch):
    """A socket that listens in the place of Ponemah."""
    module = sys.modules[Ponemah.__module__]
    monkeypatch.setattr(module, "POLL", 0.02)
    monkeypatch.setattr(module, "RETRY", 0.02)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(5)
        yield listener


def add_reader(graph: Graph, server: socket.socket, *names: str) -> Ponemah:
    """Adds a node that reads the server and has a parameter of each name."""
    node = graph.add(Ponemah, {"parameters": list(range(len(names)))})
    node.host, node.port = "127.0.0.1", float(server.getsockname()[1])
    for parameter, name in zip(node.parameters, names, strict=True):
        parameter.name = LABELS[name]
    return node


def accept(server: socket.socket) -> socket.socket:
    """Takes the connection that a stream opens."""
    client, _ = server.accept()
    client.settimeout(5)
    return client


def find_stream(node: Ponemah) -> Stream:
    """Returns the stream that a node reads."""
    stream = node.stream
    assert stream is not None
    return stream


def wait_for(graph: Graph, condition: Callable[[], object]):
    """Runs the graph until a condition holds."""
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        graph.flush()
        time.sleep(0.005)


def test_ponemah_offers_each_number_of_a_pressure_line(server: socket.socket):
    errors = []
    graph = Graph(failed=errors.append)
    names = PRESSURE.split(",")[3:]
    new = graph.add(Ponemah)
    assert list(LABELS) == names
    assert LABELS["Sys"] == "Systolic Blood Pressure"
    assert [parameter.name for parameter in new.parameters] == ["Mean Arterial Pressure"]
    assert new.inputs["parameters.0.name"].choices == tuple(LABELS.values())
    new.parameters[0].name = "Sys"
    graph.flush()
    assert new.parameters[0].name == LABELS["Mean"]
    assert "received 'Sys'" in errors.pop()
    graph.remove(new)
    node = add_reader(graph, server, *names)
    graph.play()
    client = accept(server)
    numbers = dict(zip(names, range(1, 26), strict=True))
    client.sendall(encode_messages(make_header(0, 1228044), make_line(0, **numbers)))
    wait_for(graph, lambda: "received" in node.sent)
    assert [node.sent[f"parameters.{key}.out"] for key in range(25)] == list(numbers.values())
    assert errors == []
    graph.pause()


def test_ponemah_sends_the_values_of_each_line_in_both_formats(server: socket.socket):
    assert all(len(message) == length for message, length in (NOTE | COMMAS).items())
    errors = []
    graph = Graph(failed=errors.append)
    node, counter = add_reader(graph, server, "Num", "ET"), graph.add(Counter)
    graph.connect(node, "received", counter, "trigger")
    graph.play()
    client = accept(server)
    wait_for(graph, lambda: node.sent.get("connected"))
    assert counter.count == 0
    sent = encode_messages(*NOTE)
    client.sendall(sent[:150])
    time.sleep(0.05)
    client.sendall(sent[150:])
    wait_for(graph, lambda: counter.count == 1)
    assert (node.sent["parameters.0.out"], node.sent["parameters.1.out"]) == (2.0, 1000.0)
    node.channel = "CHN1"
    node.parameters[0].name, node.parameters[1].name = LABELS["Mean"], LABELS["Num"]
    client.sendall(encode_messages(*COMMAS, *list(NOTE)[1:], *list(COMMAS)[1:]))
    wait_for(graph, lambda: counter.count == 3)
    assert (node.sent["parameters.0.out"], node.sent["parameters.1.out"]) == (0.58, 14.0)
    assert errors == []
    graph.pause()
    assert client.recv(1) == b""


def test_ponemah_nodes_share_a_connection_and_each_reads_its_subject(server: socket.socket):
    graph = Graph()
    first, second = (add_reader(graph, server, "Mean", "HR") for _ in range(2))
    first.subject, second.subject = "1228044", "1228045"
    graph.play()
    client = accept(server)
    client.sendall(encode_messages(make_header(0, 1228044), make_header(1, 1228045)))
    client.sendall(encode_messages(make_line(0, Mean=93.5, HR=410), make_line(1, Mean=101.25, HR=388)))
    wait_for(graph, lambda: "received" in first.sent and "received" in second.sent)
    assert (first.sent["parameters.0.out"], first.sent["parameters.1.out"]) == (93.5, 410.0)
    assert (second.sent["parameters.0.out"], second.sent["parameters.1.out"]) == (101.25, 388.0)
    late = add_reader(graph, server, "Sys")
    wait_for(graph, lambda: late.sent.get("connected"))
    late.subject = "1228045"
    graph.flush()
    client.sendall(encode_messages(make_line(1, Sys=131)))
    wait_for(graph, lambda: "received" in late.sent)
    assert late.sent["parameters.0.out"] == 131.0
    server.settimeout(0.2)
    with pytest.raises(TimeoutError):
        server.accept()
    graph.pause()


def test_ponemah_reports_a_line_that_lacks_a_number_for_a_parameter(server: socket.socket):
    errors = []
    graph = Graph(failed=errors.append)
    node = add_reader(graph, server, "Mean", "Sys")
    graph.play()
    client = accept(server)
    client.sendall(encode_messages(*COMMAS))
    wait_for(graph, lambda: errors)
    listed = "ElapsedTime, RealTime, Num, Mean, RMax, RMin, Period, BPM, Area, TA, NPMN"
    assert errors[0] == f"Ponemah: CHN1 has no Sys. It has {listed}."
    node.channel = "Pressure"
    client.sendall(encode_messages(make_header(1, 1228044), make_line(1, Mean="")))
    wait_for(graph, lambda: len(errors) == 2)
    assert errors[1] == "Ponemah: could not convert string to float: ''"
    client.sendall(encode_messages(make_line(1, Mean=93.5) + ";7"))
    wait_for(graph, lambda: len(errors) == 3)
    assert errors[2] == "Ponemah: Pressure sent 29 values for 28 parameters."
    assert "received" not in node.sent
    client.sendall(encode_messages(make_line(1, Mean=93.5, Sys=120)))
    wait_for(graph, lambda: "received" in node.sent)
    assert node.sent["parameters.1.out"] == 120.0
    assert len(errors) == 3
    graph.pause()


def test_ponemah_connects_again_after_a_lost_connection_or_a_new_address(server: socket.socket):
    graph = Graph()
    node = add_reader(graph, server, "Mean")
    graph.play()
    accept(server).close()
    client = accept(server)
    client.sendall(encode_messages(make_header(3, 1228044), make_line(3, Mean=88)))
    wait_for(graph, lambda: node.sent.get("parameters.0.out") == 88.0)
    assert node.sent["connected"] is True
    other = socket.create_server(("127.0.0.1", 0))
    other.settimeout(5)
    node.port = float(other.getsockname()[1])
    graph.flush()
    moved = accept(other)
    assert client.recv(1) == b""
    moved.sendall(encode_messages(make_header(0, 1228044), make_line(0, Mean=90)))
    wait_for(graph, lambda: node.sent["parameters.0.out"] == 90.0)
    moved.close()
    other.close()
    wait_for(graph, lambda: node.sent["connected"] is False)
    graph.pause()


def test_queued_line_from_previous_server_cannot_fire_after_address_change(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Stream, "run", lambda _self: None)
    graph = Graph()
    node, counter = graph.add(Ponemah), graph.add(Counter)
    graph.connect(node, "received", counter, "trigger")
    graph.play()
    graph.flush()
    old = find_stream(node)
    monkeypatch.setattr(
        Stream, "receive_messages", lambda _self, _connection: [make_header(0, "A"), make_line(0, Mean=98)]
    )
    node.host = "new-server"
    old.read(Mock(spec=socket.socket))
    graph.flush()
    assert node.stream is not old
    assert counter.count == 0
    assert "parameters.0.out" not in node.sent
    find_stream(node).read(Mock(spec=socket.socket))
    graph.flush()
    assert counter.count == 1
    assert node.sent["parameters.0.out"] == 98
    graph.pause()


def test_ponemah_keeps_connection_transitions_in_order(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Stream, "run", lambda _self: None)
    graph = Graph()
    first = graph.add(Ponemah)
    graph.play()
    find_stream(first).tell(is_connected=True)
    late = graph.add(Ponemah)
    find_stream(first).tell(is_connected=False)
    states = {first: [], late: []}
    graph.changed = lambda node, port: states[node].append(node.sent[port])
    graph.flush()
    assert states == {first: [False, True, False], late: [True, False]}
    graph.pause()


def test_ponemah_rejoin_discards_queued_work_from_the_same_stream(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Stream, "run", lambda _self: None)
    monkeypatch.setattr(
        Stream, "receive_messages", lambda _self, _connection: [make_header(0, "A"), make_line(0, Mean=98)]
    )
    graph = Graph()
    first, second = graph.add(Ponemah), graph.add(Ponemah)
    graph.play()
    graph.flush()
    find_stream(first).tell(is_connected=True)
    find_stream(first).read(Mock(spec=socket.socket))
    graph.remove(second)
    graph.readmit([second], [])
    states = []
    graph.changed = lambda node, port: (
        states.append(node.sent[port]) if node is second and port == "connected" else None
    )
    graph.flush()
    assert first.sent["parameters.0.out"] == 98
    assert states == [True]
    assert "parameters.0.out" not in second.sent
    graph.pause()


@pytest.mark.parametrize("invalid", [0, -1, 65536, 6732.5, None])
def test_ponemah_rejects_invalid_ports_and_recovers(monkeypatch: pytest.MonkeyPatch, invalid: float | None):
    monkeypatch.setattr(Stream, "run", lambda _self: None)
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(Ponemah)
    node.port = invalid
    graph.play()
    graph.flush()
    message = "Ponemah: Port must be a whole number from 1 to 65535."
    assert errors == [message]
    assert node.stream is None
    assert node.sent["connected"] is False

    node.port = 6732
    graph.flush()
    first = find_stream(node)
    first.tell(is_connected=True)
    graph.flush()
    assert first.address == ("localhost", 6732)
    assert node.sent["connected"] is True
    assert not graph.copy_failures()
    node.port = invalid
    graph.flush()
    assert first.closed.is_set()
    assert node.stream is None
    assert node.sent["connected"] is False
    assert errors == [message, message]

    graph.pause()
    node.port = 6733
    graph.play()
    graph.flush()
    assert find_stream(node).address == ("localhost", 6733)
    assert errors == [message, message]
    graph.pause()
