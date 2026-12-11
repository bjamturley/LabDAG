from __future__ import annotations

import datetime as dt
import json
import pathlib
import threading
import time
from collections.abc import Callable, Generator
from functools import partial

import numpy as np
import pytest

import labdag as ld
from labdag.graph import Graph
from labdag.node import Missing


def play_graph(**hooks: Callable) -> Graph:
    graph = Graph(**hooks)
    graph.play()
    return graph


class Source(ld.Node):
    KIND = "test.source"
    out = ld.Out(ld.Number)


class Above(ld.Node):
    KIND = "test.above"
    value = ld.In(ld.Number, is_required=True)
    limit = ld.In(ld.Number, is_required=True)
    out = ld.Out(ld.Bool)

    def update(self, _ports: set[str]):
        self.out = self.value > self.limit


class Both(ld.Node):
    KIND = "test.both"
    a = ld.In(ld.Bool)
    b = ld.In(ld.Bool)
    out = ld.Out(ld.Bool)

    def update(self, _ports: set[str]):
        self.out = self.a and self.b


class Counter(ld.Node):
    trigger = ld.In(ld.Trigger)

    def start(self):
        self.count = 0

    def update(self, ports: set[str]) -> Generator[None] | None:
        self.count += "trigger" in ports


def test_value_flows_downstream():
    graph = play_graph()
    source, above = graph.add(Source), graph.add(Above)
    graph.connect(source, "out", above, "value")
    source.out = 5.0
    graph.flush()
    assert above.value == 5.0
    assert above.sent["out"] is True


def test_new_wire_delivers_latest_state():
    graph = play_graph()
    source, above = graph.add(Source), graph.add(Above)
    source.out = 5.0
    graph.flush()
    graph.connect(source, "out", above, "value")
    graph.flush()
    assert above.value == 5.0


def test_wire_replay_respects_queued_edits_and_newer_emissions():
    graph = play_graph()
    source, sink = graph.add(Source), graph.add(Above)
    source.out = 5.0
    graph.flush()
    sink.value = -1.0
    graph.connect(source, "out", sink, "value")
    graph.flush()
    assert sink.value == 5.0
    source.out = 7.0
    graph.connect(source, "out", sink, "value")
    graph.flush()
    assert sink.value == 7.0


def test_node_updates_after_every_node_upstream():
    """A value that jumps across a range never looks in range to a node downstream."""
    graph = play_graph()
    source, low, high, relay, both, counter = (
        graph.add(Source),
        graph.add(Above),
        graph.add(Above),
        graph.add(Both),
        graph.add(Both),
        graph.add(Counter),
    )
    graph.send(low, "limit", 100.0)
    graph.send(high, "value", 105.0)
    graph.connect(source, "out", low, "value")
    graph.connect(source, "out", high, "limit")
    graph.connect(low, "out", both, "a")
    graph.connect(high, "out", relay, "a")
    graph.connect(high, "out", relay, "b")
    graph.connect(relay, "out", both, "b")
    graph.connect(both, "out", counter, "trigger")
    for value in (90.0, 110.0):
        source.out = value
        graph.flush()
    assert counter.count == 0
    source.out = 102.0
    graph.flush()
    assert counter.count == 1


def test_trigger_fires_on_rising_edge():
    graph = play_graph()
    counter = graph.add(Counter)
    for value in (True, True, False, True):
        graph.send(counter, "trigger", value)
    graph.flush()
    assert counter.count == 2


def test_explicit_and_wired_pulses_set_required_trigger_during_update():
    levels = []

    class Button(ld.Node):
        trigger = ld.In(ld.Trigger, is_required=True)

        def update(self, ports: set[str]):
            levels.append((ports, self.trigger))

    graph = Graph()
    source, button = graph.add(Pulse), graph.add(Button)
    graph.connect(source, "out", button, "trigger")
    for _ in range(2):
        button.fire("trigger")
    graph.play()
    graph.flush()
    source.fire("out")
    graph.flush()
    assert levels == [({"trigger"}, True)] * 3
    assert button.trigger is False


def test_empty_required_input_drops_the_pulses_that_arrive():
    class Gate(ld.Node):
        value = ld.In(ld.Number, None, is_required=True)
        trigger = ld.In(ld.Trigger)

        def __init__(self, graph: Graph):
            super().__init__(graph)
            self.calls = []

        def update(self, ports: set[str]):
            self.calls.append(ports)

    graph = play_graph()
    gate = graph.add(Gate)
    gate.fire("trigger")
    graph.flush()
    assert not gate.calls
    assert gate.trigger is False
    gate.value = 1.0
    graph.flush()
    assert gate.calls == [{"value"}]


def test_queued_fire_ignores_removed_then_recreated_stack_input():
    updates = []

    class Rows(ld.Node):
        rows = ld.Stack(trigger=ld.In(ld.Trigger))

        def update(self, ports: set[str]):
            updates.append(ports)

    graph = play_graph()
    node = graph.add(Rows)
    node.fire(node.rows[0].format_port("trigger"))
    graph.pop(node, "rows", 0)
    graph.push(node, "rows", 0)
    graph.flush()
    assert updates == [{"rows"}]


def test_generator_receives_pulse_after_its_previous_update_yields():
    levels = []

    class Receiver(ld.Node):
        trigger = ld.In(ld.Trigger)

        def update(self, ports: set[str]) -> Generator[None]:
            if "trigger" in ports:
                levels.append(self.trigger)
            else:
                self.fire("trigger")
                yield

    graph = play_graph()
    receiver = graph.add(Receiver)
    graph.flush()
    assert levels == [True]
    assert receiver.trigger is False


@pytest.mark.usefixtures("isolated_types")
def test_trigger_edges_follow_registered_bool_cast():
    class Reading:
        def __init__(self, value: int):
            self.value = value

    wire_type = ld.register_type(ld.DataType("Gate reading"))
    ld.register_python_type(Reading, wire_type)
    ld.register_cast(wire_type, ld.Bool, lambda reading: reading.value > 2)

    class Readings(ld.Node):
        fixed = ld.Out(wire_type)
        dynamic = ld.Out(ld.Any)

    graph = play_graph()
    source = graph.add(Readings)
    for port in ("fixed", "dynamic"):
        counter = graph.add(Counter)
        graph.connect(source, port, counter, "trigger")
        for value in (1, 8, 10, 2, 3):
            source.emit(port, Reading(value))
        graph.flush()
        assert counter.count == 2


def test_union_output_exposes_its_current_member_during_delivery_and_replay():
    members = ld.Number | ld.Text

    class Source(ld.Node):
        out = ld.Out(members)

    class Sink(ld.Node):
        value = ld.In(members)

    graph = play_graph()
    source, target = graph.add(Source), graph.add(Sink)
    source.out = "007"
    graph.flush()
    graph.connect(source, "out", target, "value")
    graph.flush()
    assert graph.resolve_input_type(target, "value") is ld.Text
    assert target.value == "007"
    source.out = 3
    graph.flush()
    assert graph.resolve_input_type(target, "value") is ld.Number
    assert target.value == 3


def test_rewire_failure_leaves_no_detached_nodes_in_scheduler():
    updates = []

    class Broken(ld.Node):
        def rewired(self):
            self.touch()
            raise LookupError("cannot rewire")

        def update(self, _ports: set[str]):
            updates.append(self)

    graph = Graph()
    with pytest.raises(LookupError, match="cannot rewire"):
        graph.add(Broken)
    graph.play()
    graph.flush()
    assert not graph.nodes
    assert not graph.rank
    assert not updates


def test_attachment_and_wires_reject_nodes_outside_the_graph():
    graph = Graph()
    target = graph.add(Above)
    detached, foreign = graph.create(Source), Graph().add(Source)
    for source in (detached, foreign):
        with pytest.raises(ValueError, match="Both ends"):
            graph.connect(source, "out", target, "value")
    for group in ([foreign], [target], [detached, detached]):
        with pytest.raises(ValueError, match="detached nodes"):
            graph.attach(group)
    assert graph.nodes == [target]
    assert list(graph.rank) == [target]
    assert not graph.wires
    graph.readmit([detached], [(detached, "out", target, "value")])
    assert graph.find_sources(target, "value") == [(detached, "out")]


def test_wire_requires_an_output_and_an_input():
    graph = Graph()
    source, first, second = graph.add(Source), graph.add(Above), graph.add(Above)
    graph.connect(source, "out", second, "value")
    with pytest.raises(ValueError, match=r"Above\.limit is not an output"):
        graph.connect(first, "limit", second, "value")
    with pytest.raises(ValueError, match=r"Above\.out is not an input"):
        graph.connect(source, "out", second, "out")
    assert graph.wires == [(source, "out", second, "value")]

    saved = graph.dump()
    saved["wires"] = [[1, "limit", 2, "value"]]
    with pytest.raises(ValueError, match=r"Above\.limit is not an output"):
        graph.load(saved, [Above, Source])
    assert graph.nodes == [source, first, second]
    assert graph.wires == [(source, "out", second, "value")]


def test_failed_start_restores_wire_replaced_during_attachment():
    class Broken(Source):
        def start(self):
            raise LookupError("cannot start")

    graph = play_graph()
    source, target = graph.add(Source), graph.add(Above)
    graph.connect(source, "out", target, "value")
    node = graph.create(Broken)
    with pytest.raises(LookupError, match="cannot start"):
        graph.attach([node], [(node, "out", target, "value")])
    assert graph.nodes == [source, target]
    assert node not in graph.rank
    assert graph.find_sources(target, "value") == [(source, "out")]
    source.out = 9
    graph.flush()
    assert target.value == 9


def test_paused_trigger_edges_wait_for_play_without_requesting_another_flush():
    woke = threading.Event()
    graph = Graph(wake=woke.set)
    counter = graph.add(Counter)
    for _ in range(3):
        counter.trigger = True
        counter.trigger = False
    woke.clear()
    graph.flush()
    assert not woke.is_set()
    graph.play()
    graph.flush()
    assert counter.count == 3


def test_removing_a_stack_entry_drops_its_waiting_trigger_edges():
    updates = []

    class Rows(ld.Node):
        rows = ld.Stack(trigger=ld.In(ld.Trigger))

        def update(self, ports: set[str]):
            updates.append(ports)

    graph = Graph()
    node = graph.add(Rows)
    for _ in range(3):
        node.rows[0].trigger = True
        node.rows[0].trigger = False
    graph.flush()
    graph.pop(node, "rows", 0)
    graph.push(node, "rows", 0)
    graph.play()
    graph.flush()
    assert updates == [{"rows"}]


class Either(ld.Node):
    value = ld.In(ld.Number | ld.Text)


def test_input_of_two_types_accepts_either():
    graph = play_graph()
    source, both, either = graph.add(Source), graph.add(Both), graph.add(Either)
    graph.connect(source, "out", either, "value")
    with pytest.raises(ValueError, match="Bool -> Number or Text input mismatch"):
        graph.connect(both, "out", either, "value")


def test_type_joined_with_any_accepts_every_type_and_reads_text():
    wire_type = ld.Number | ld.Text | ld.Any
    assert all(wire_type.can_accept(other) for other in (ld.Bool, ld.Array, ld.List, DATE))
    assert wire_type.parse is not None
    assert wire_type.parse("2.5") == 2.5
    assert wire_type.parse("run") == "run"
    assert ld.List.can_accept(ld.Array)
    assert not ld.Array.can_accept(ld.List)


def test_new_node_updates_once_when_the_graph_plays():
    updated = []
    graph = Graph(updated=updated.append)
    table = graph.add(Table)
    graph.play()
    graph.flush()
    assert table.calls == [{"rows"}]
    assert updated == [table]
    graph.send(table, "rows.0.value", 3.0)
    graph.flush()
    assert table.calls[1:] == [{"rows.0.value"}]
    assert updated == [table, table]


def test_port_cannot_take_a_name_that_a_node_uses():
    with pytest.raises(TypeError, match="Shadow has a port named values"):

        class Shadow(ld.Node):
            values = ld.Stack(value=ld.In(ld.Number))


def test_node_reserves_every_name_that_it_sets_on_itself():
    class Bare(ld.Node):
        out = ld.Out(ld.Number)

    node = Graph().add(Bare)
    assert set(vars(node)) <= ld.Node.USED


def test_connect_rejects_type_mismatch_and_loop():
    graph = play_graph()
    source, first, second = graph.add(Source), graph.add(Both), graph.add(Both)
    with pytest.raises(ValueError, match="Number -> Bool input mismatch"):
        graph.connect(source, "out", first, "a")
    graph.connect(first, "out", second, "a")
    with pytest.raises(ValueError, match="The wire closes a loop"):
        graph.connect(second, "out", first, "a")
    assert graph.wires == [(first, "out", second, "a")]


def test_rejected_replacement_preserves_port_queries_and_delivery():
    graph = play_graph()
    source, wrong, target = graph.add(Source), graph.add(Both), graph.add(Above)
    graph.connect(source, "out", target, "value")
    with pytest.raises(ValueError, match="Bool -> Number input mismatch"):
        graph.connect(wrong, "out", target, "value")
    assert graph.find_sources(target, "value") == [(source, "out")]
    assert graph.resolve(target, "value") == ld.Number
    source.out = 7.0
    wrong.out = True
    graph.flush()
    assert target.value == 7.0


def test_remove_unwires_node():
    graph = play_graph()
    source, above = graph.add(Source), graph.add(Above)
    graph.connect(source, "out", above, "value")
    graph.remove(source)
    assert graph.wires == []
    assert graph.nodes == [above]


def test_remove_nodes_keeps_graph_intact_on_type_mismatch():
    class Forward(ld.Node):
        KIND = "test.forward"
        pulse = ld.In(ld.Trigger)
        out = ld.Out(ld.Any, like="pulse")

    class Sink(ld.Node):
        KIND = "test.sink"
        value = ld.In(ld.DataType("Pulse only", takes=(ld.Trigger,)))

    graph = Graph()
    pulse, switch, forward, sink = graph.add(Pulse), graph.add(Both), graph.add(Forward), graph.add(Sink)
    graph.connect(pulse, "out", forward, "pulse")
    graph.connect(switch, "out", forward, "pulse")
    graph.connect(forward, "out", sink, "value")
    before = graph.dump()
    with pytest.raises(ValueError, match="Bool -> Pulse only input mismatch"):
        graph.remove(pulse)
    assert graph.dump() == before
    assert graph.resolve(forward, "out") == ld.Trigger
    removed = graph.remove(pulse, sink)
    assert graph.nodes == [switch, forward]
    assert graph.resolve(forward, "out") == ld.Bool
    assert removed == [(pulse, "out", forward, "pulse"), (forward, "out", sink, "value")]
    graph.readmit([pulse, sink], removed)
    assert graph.resolve(forward, "out") == ld.Trigger


def test_remove_nodes_cancels_replays_and_restores_surviving_file_inputs():
    opened = []

    def read(path: str) -> str:
        opened.append(path)
        return path

    binary = ld.DataType("Binary", load_file=read)

    class Feed(ld.Node):
        out = ld.Out(binary)

    class File(ld.Node):
        value = ld.In(binary)

    graph = play_graph()
    source, removed, kept = graph.add(Feed), graph.add(File), graph.add(File)
    graph.set_file(removed, "value", "first")
    graph.set_file(kept, "value", "second")
    source.out = "live"
    graph.flush()
    for sink in (removed, kept):
        graph.connect(source, "out", sink, "value")
    opened.clear()
    wires = graph.remove(source, removed)
    graph.flush()
    assert opened == ["second"]
    assert kept.value == "second"
    graph.readmit([source, removed], wires)
    graph.flush()
    assert kept.value == removed.value == "live"


def test_adopting_a_replacement_wire_restores_the_file_only_after_disconnection():
    wire_type = ld.DataType("File contents", load_file=str)

    class Feed(ld.Node):
        out = ld.Out(wire_type)

    class File(ld.Node):
        value = ld.In(wire_type)

    graph = play_graph(failed=pytest.fail)
    first, second, sink = graph.add(Feed), graph.add(Feed), graph.add(File)
    graph.set_file(sink, "value", "local")
    graph.connect(first, "out", sink, "value")
    first.out, second.out = "first", "second"
    graph.flush()
    graph.adopt([(second, "out", sink, "value")])
    graph.flush()
    assert sink.value == "second"
    graph.adopt([])
    graph.flush()
    assert sink.value == "local"


def test_other_thread_emits_through_wake():
    woke = threading.Event()
    graph = play_graph(wake=woke.set)
    source, above = graph.add(Source), graph.add(Above)
    graph.connect(source, "out", above, "value")
    graph.flush()
    woke.clear()
    thread = threading.Thread(target=lambda: setattr(source, "out", 7.0))
    thread.start()
    thread.join()
    assert woke.is_set()
    assert above.value == 0.0
    woke.clear()
    graph.flush()
    assert above.value == 7.0
    assert not woke.is_set()


class Pass(ld.Node):
    value = ld.In(ld.Any)
    out = ld.Out(ld.Any, like="value")

    def start(self):
        self.updates = 0

    def update(self, _ports: set[str]):
        self.updates += 1
        self.out = self.value


def test_readmit_takes_a_removed_node_back_with_wires_that_deliver():
    graph = play_graph()
    source, passes, both = graph.add(Source), graph.add(Pass), graph.add(Both)
    graph.connect(source, "out", passes, "value")
    source.out = 5.0
    graph.flush()
    wires = list(graph.wires)
    graph.remove(source)
    assert passes.value is None
    graph.connect(passes, "out", both, "a")
    with pytest.raises(ValueError, match="Number -> Bool input mismatch"):
        graph.readmit([source], wires)
    assert graph.nodes == [passes, both]
    assert graph.wires == [(passes, "out", both, "a")]
    graph.disconnect(passes, "out", both, "a")
    graph.readmit([source], wires)
    graph.flush()
    assert graph.nodes == [passes, both, source]
    assert graph.wires == wires
    assert passes.value == 5.0


def test_output_like_input_sends_the_type_that_input_receives():
    graph = play_graph()
    source, passes, both = graph.add(Source), graph.add(Pass), graph.add(Both)
    assert graph.resolve(passes, "out") == ld.Any
    graph.connect(passes, "out", both, "a")
    with pytest.raises(ValueError, match="Number -> Bool input mismatch"):
        graph.connect(source, "out", passes, "value")
    graph.disconnect(passes, "out", both, "a")
    graph.connect(source, "out", passes, "value")
    assert graph.resolve(passes, "out") == ld.Number
    with pytest.raises(ValueError, match="Number -> Bool input mismatch"):
        graph.connect(passes, "out", both, "a")


def test_any_output_checks_live_and_replayed_values_and_recovers_on_a_bool():
    class Dynamic(ld.Node):
        out = ld.Out(ld.Any)

    class Arrays(ld.Node):
        value = ld.In(ld.Array)

    errors = []
    graph = play_graph(failed=errors.append)
    source, counter, arrays, both = graph.add(Dynamic), graph.add(Counter), graph.add(Arrays), graph.add(Both)
    graph.connect(source, "out", counter, "trigger")
    graph.connect(source, "out", arrays, "value")
    source.out = np.array([1, 2])
    graph.flush()
    graph.connect(source, "out", both, "a")
    graph.flush()
    np.testing.assert_array_equal(arrays.value, [1, 2])
    assert counter.count == 0
    assert both.a is False
    assert errors == [
        "Counter.trigger: Array -> Trigger input mismatch",
        "Both.a: Array -> Bool input mismatch",
    ]
    source.out = np.bool_(True)
    source.out = True
    graph.flush()
    assert counter.count == 1
    assert both.a
    assert len(errors) == 3
    assert errors[-1] == "Arrays.value: Bool -> Array input mismatch"
    assert set(graph.copy_failures()) == {(arrays, "value input")}


@pytest.mark.parametrize(("value", "name"), [({"ready": True}, "Record"), (type("Bool", (), {})(), "Bool")])
def test_dynamic_values_only_reach_compatible_inputs(value: object, name: str):
    class Dynamic(ld.Node):
        out = ld.Out(ld.Any)

    errors = []
    graph = play_graph(failed=errors.append)
    source, counter, both, passes = graph.add(Dynamic), graph.add(Counter), graph.add(Both), graph.add(Pass)
    graph.connect(source, "out", counter, "trigger")
    graph.connect(source, "out", passes, "value")
    source.out = value
    graph.flush()
    graph.connect(source, "out", both, "a")
    graph.flush()
    assert passes.value is value
    assert counter.count == 0
    assert both.a is False
    assert errors == [
        f"Counter.trigger: {name} -> Trigger input mismatch",
        f"Both.a: {name} -> Bool input mismatch",
    ]
    source.out = True
    graph.flush()
    assert counter.count == 1
    assert both.a is True
    source.out = None
    graph.flush()
    assert both.a is None
    assert len(errors) == 2


def test_input_without_a_value_of_its_own_holds_what_its_wire_delivers():
    graph = play_graph()
    source, other, passes = graph.add(Source), graph.add(Source), graph.add(Pass)
    source.out = 5.0
    graph.flush()
    assert passes.updates == 1
    graph.connect(source, "out", passes, "value")
    graph.flush()
    assert passes.value == 5.0
    assert passes.updates == 2
    graph.pause()
    graph.play()
    graph.flush()
    assert passes.value == 5.0
    assert passes.sent["out"] == 5.0
    graph.connect(other, "out", passes, "value")
    graph.flush()
    assert passes.value is None
    graph.connect(source, "out", passes, "value")
    graph.disconnect(source, "out", passes, "value")
    assert passes.value is None


class Pulse(ld.Node):
    KIND = "test.pulse"
    out = ld.Out(ld.Trigger)


def test_trigger_wire_starts_low_on_connect_and_load():
    class Enabled(ld.Node):
        KIND = "test.enabled"
        enabled = ld.In(ld.Bool, default=True)

        def start(self):
            self.initial = self.enabled

        def update(self, _ports: set[str]):
            updates.append(self.enabled)

    updates = []
    graph = play_graph()
    pulse, target = graph.add(Pulse), graph.add(Enabled)
    graph.flush()
    graph.connect(pulse, "out", target, "enabled")
    graph.flush()
    assert updates == [True, False]
    pulse.out = True
    graph.flush()
    assert updates[-2:] == [True, False]

    saved = graph.dump()
    saved["nodes"][1]["values"]["enabled"] = True
    reopened = play_graph()
    _, target = reopened.load(saved, [Pulse, Enabled])
    assert isinstance(target, Enabled)
    assert target.initial is False

    paused = Graph()
    pulse, target = paused.add(Pulse), paused.add(Enabled)
    target.enabled = True
    paused.connect(pulse, "out", target, "enabled")
    paused.play()
    assert target.initial is False


def test_each_value_from_trigger_output_fires():
    graph = play_graph()
    pulse, counter = graph.add(Pulse), graph.add(Counter)
    graph.connect(pulse, "out", counter, "trigger")
    for _ in range(3):
        pulse.out = True
    graph.flush()
    assert counter.count == 3


def test_bool_input_is_true_for_one_update_at_each_value_of_a_trigger_output():
    graph = play_graph()
    pulse, both, counter = graph.add(Pulse), graph.add(Both), graph.add(Counter)
    graph.connect(pulse, "out", both, "b")
    graph.connect(both, "out", counter, "trigger")
    for _ in range(2):
        pulse.out = True
    graph.flush()
    assert counter.count == 0
    assert both.b is False
    graph.send(both, "a", value=True)
    for _ in range(3):
        pulse.out = True
    graph.flush()
    assert counter.count == 3
    assert both.b is False
    assert both.sent["out"] is False
    late = graph.add(Both)
    graph.connect(pulse, "out", late, "a")
    graph.flush()
    assert late.a is False


def test_bool_inputs_from_one_pulse_fall_together():
    class Different(Both):
        def update(self, _ports: set[str]):
            self.out = self.a != self.b

    graph = play_graph()
    pulse, different, counter = graph.add(Pulse), graph.add(Different), graph.add(Counter)
    for port in ("a", "b"):
        graph.connect(pulse, "out", different, port)
    graph.connect(different, "out", counter, "trigger")
    pulse.out = True
    graph.flush()
    assert counter.count == 0
    assert different.a is different.b is False


def test_converging_pulses_each_get_a_downstream_turn():
    class Relay(ld.Node):
        trigger = ld.In(ld.Trigger)
        out = ld.Out(ld.Trigger)

        def update(self, ports: set[str]):
            if "trigger" in ports:
                self.out = True

    graph = play_graph()
    source, receiver, counter = graph.add(Pulse), graph.add(Relay), graph.add(Counter)
    for _ in range(3):
        branch = graph.add(Relay)
        graph.connect(source, "out", branch, "trigger")
        graph.connect(branch, "out", receiver, "trigger")
    graph.connect(receiver, "out", counter, "trigger")
    source.out = True
    graph.flush()
    assert counter.count == 3


def test_trigger_input_takes_many_wires_and_each_fires_on_its_own_turn():
    graph = play_graph()
    pulse, low, high, counter = graph.add(Pulse), graph.add(Above), graph.add(Above), graph.add(Counter)
    for source in (pulse, low, high):
        graph.connect(source, "out", counter, "trigger")
    graph.connect(pulse, "out", counter, "trigger")
    assert len(graph.wires) == 3
    graph.flush()
    graph.send(low, "value", 1.0)
    graph.flush()
    assert counter.count == 1
    graph.send(high, "value", 1.0)
    graph.send(low, "value", 2.0)
    graph.flush()
    assert counter.count == 2
    pulse.out = True
    graph.flush()
    assert counter.count == 3
    graph.disconnect(low, "out", counter, "trigger")
    assert graph.wires == [(high, "out", counter, "trigger"), (pulse, "out", counter, "trigger")]


def test_yielding_node_consumes_each_converging_pulse():
    class Burst(ld.Node):
        a = ld.Out(ld.Trigger)
        b = ld.Out(ld.Trigger)
        c = ld.Out(ld.Trigger)
        d = ld.Out(ld.Trigger)

        def update(self, _ports: set[str]):
            self.a = self.b = self.c = self.d = True

    class Receiver(Counter):
        def update(self, ports: set[str]) -> Generator[None]:
            super().update(ports)
            yield

    graph = play_graph(failed=pytest.fail)
    burst, receiver = graph.add(Burst), graph.add(Receiver)
    for port in burst.outputs:
        graph.connect(burst, port, receiver, "trigger")
    graph.flush(seconds=1)
    assert receiver.count == 4
    assert not graph.queued_pulses
    assert not graph.active_generators


def test_wire_carries_only_the_values_that_its_output_sends():
    carried = []
    graph = play_graph(carried=carried.append)
    source, above, counter = graph.add(Source), graph.add(Above), graph.add(Counter)
    graph.send(above, "limit", 9.0)
    source.out = 5.0
    graph.flush()
    graph.connect(source, "out", above, "value")
    graph.connect(above, "out", counter, "trigger")
    graph.flush()
    assert above.value == 5.0
    assert carried == []
    source.out = 6.0
    graph.flush()
    assert carried == [(source, "out", above, "value")]
    graph.send(above, "limit", 0.0)
    graph.flush()
    assert carried[1:] == [(above, "out", counter, "trigger")]


class Stamp(ld.Node):
    value = ld.In(ld.Number)
    trigger = ld.In(ld.Trigger)
    out = ld.Out(ld.Number)

    def update(self, ports: set[str]):
        if "trigger" in ports:
            self.value = 42.0
        else:
            self.out = self.value


class Sample(ld.Node):
    value = ld.In(ld.Number)
    trigger = ld.In(ld.Trigger)

    def start(self):
        self.seen = []

    def update(self, ports: set[str]):
        if "trigger" in ports:
            self.seen.append(self.value)


def test_node_that_assigns_its_input_sends_within_the_same_flush_step():
    graph = play_graph()
    pulse, stamp, sample = graph.add(Pulse), graph.add(Stamp), graph.add(Sample)
    graph.connect(pulse, "out", stamp, "trigger")
    graph.connect(pulse, "out", sample, "trigger")
    graph.connect(stamp, "out", sample, "value")
    pulse.out = True
    graph.flush()
    assert sample.seen == [42.0]


class Table(ld.Node):
    KIND = "test.table"
    rows = ld.Stack(value=ld.In(ld.Number, 2.0), out=ld.Out(ld.Number))

    def start(self):
        self.calls = []

    def update(self, ports: set[str]):
        self.calls.append(ports)
        for row in self.rows:
            value = row.value
            assert isinstance(value, float)
            row.out = value * 10


def test_stack_grows_and_shrinks():
    graph = play_graph()
    table, above = graph.add(Table), graph.add(Above)
    graph.push(table, "rows")
    graph.flush()
    assert table.stacks == {"rows": [0, 1]}
    assert [entry.value for entry in table.rows] == [2.0, 2.0]
    table.rows[1].value = 3.0
    graph.connect(table, "rows.0.out", above, "value")
    graph.connect(table, "rows.1.out", above, "limit")
    graph.flush()
    assert (above.value, above.limit) == (20.0, 30.0)
    graph.pop(table, "rows", 0)
    graph.flush()
    assert table.stacks == {"rows": [1]}
    assert graph.wires == [(table, "rows.1.out", above, "limit")]
    assert set(table.inputs) == {"rows.1.value"}
    assert set(table.outputs) == {"rows.1.out"}
    assert table.calls[-1] == {"rows"}
    graph.push(table, "rows")
    assert table.stacks == {"rows": [1, 2]}
    graph.pop(table, "rows", 2)
    graph.push(table, "rows")
    assert table.stacks == {"rows": [1, 3]}


def test_dump_keeps_independent_stack_keys():
    graph = Graph()
    table = graph.add(Table)
    saved = graph.dump()
    graph.push(table, "rows")
    assert saved["nodes"][0]["stacks"] == {"rows": [0]}
    saved["nodes"][0]["stacks"]["rows"].clear()
    assert table.stacks == {"rows": [0, 1]}


DATE = ld.DataType("Date", dt.date(1970, 1, 1), parse=dt.date.fromisoformat, encode=str)


class Day(ld.Node):
    KIND = "test.day"
    value = ld.In(DATE)


def test_invalid_data_from_a_custom_encoder_fails_to_save():
    class Invalid(ld.Node):
        KIND = "test.invalid"
        value = ld.In(ld.DataType("Invalid", 0, encode=lambda value: {"x": np.int64(value)}))

    graph = Graph()
    graph.add(Invalid)
    with pytest.raises(ValueError, match=r"Cannot save test\.invalid\.value: .*not JSON serializable"):
        graph.dump()


def test_dump_and_load_restore_the_graph():
    graph = play_graph()
    _, above, table, day = graph.add(Source), graph.add(Above), graph.add(Table), graph.add(Day)
    graph.push(table, "rows")
    graph.pop(table, "rows", 0)
    graph.send(table, "rows.1.value", 7.0)
    graph.send(above, "limit", 3.0)
    graph.send(day, "value", dt.date(2026, 12, 1))
    graph.connect(table, "rows.1.out", above, "value")
    graph.flush()
    graph.send(above, "value", np.arange(3))
    graph.flush()
    saved = json.loads(json.dumps(graph.dump()))
    assert "value" not in saved["nodes"][1]["values"]

    copy = play_graph()
    copy.load(saved, [Source, Above, Table, Day])
    copy.flush()
    _, above, table, day = copy.nodes
    assert [type(node) for node in copy.nodes] == [Source, Above, Table, Day]
    assert isinstance(above, Above)
    assert isinstance(day, Day)
    assert table.stacks == {"rows": [1]}
    assert copy.wires == [(table, "rows.1.out", above, "value")]
    assert (above.value, above.limit) == (70.0, 3.0)
    assert day.value == dt.date(2026, 12, 1)
    part = copy.dump([above])
    assert len(part["nodes"]) == 1
    assert part["wires"] == []
    pair = copy.load(copy.dump([table, above]), [Above, Table])
    assert copy.wires[-1] == (pair[0], "rows.1.out", pair[1], "value")
    assert len(copy.nodes) == 6


def test_paused_graph_takes_values_but_moves_none():
    graph = Graph()
    source, above, counter = graph.add(Source), graph.add(Above), graph.add(Counter)
    graph.connect(source, "out", above, "value")
    graph.connect(above, "out", counter, "trigger")
    graph.send(above, "limit", -1.0)
    source.out = 5.0
    graph.flush()
    assert above.limit == -1.0
    assert above.value == 0.0
    assert above.sent == {}
    graph.play()
    graph.flush()
    assert above.sent == {"out": True}
    assert counter.count == 1
    graph.pause()
    source.out = -5.0
    graph.flush()
    assert above.value == 0.0


def test_restart_drops_queued_pulses_and_keeps_manual_state():
    graph = play_graph()
    pulse, sample = graph.add(Pulse), graph.add(Sample)
    graph.connect(pulse, "out", sample, "trigger")
    graph.flush()
    pulse.out = True
    graph.pause()
    pulse.out = True
    sample.value = 7.0
    graph.play()
    graph.flush()
    assert sample.seen == []
    pulse.out = True
    graph.flush()
    assert sample.seen == [7.0]


def test_pause_keeps_values_and_play_runs_only_the_updates_that_waited():
    graph = Graph()
    source, above, passes = graph.add(Source), graph.add(Above), graph.add(Pass)
    graph.connect(above, "out", passes, "value")
    graph.send(above, "value", 1.0)
    graph.play()
    graph.flush()
    assert above.sent == {"out": True}
    assert passes.updates == 1
    graph.pause()
    graph.play()
    graph.flush()
    assert above.sent == {"out": True}
    assert passes.value is True
    assert passes.updates == 0
    graph.pause()
    graph.send(above, "limit", 5.0)
    graph.flush()
    assert above.sent == {"out": True}
    graph.play()
    graph.flush()
    assert above.sent == {"out": False}
    assert passes.value is False
    assert passes.updates == 1
    graph.remove(source)


def test_node_of_an_absent_plugin_loads_as_a_placeholder_and_saves_unchanged():
    original = Graph()
    source, above = original.add(Source), original.add(Above)
    original.connect(source, "out", above, "value")
    above.limit = 3.0
    original.flush()
    saved = original.dump()
    errors = []
    graph = Graph(failed=errors.append)
    stand_in, kept = graph.load(saved, [Above])
    assert isinstance(kept, Above)
    graph.flush()
    assert isinstance(stand_in, Missing)
    assert list(stand_in.outputs) == ["out"]
    assert graph.wires == [(stand_in, "out", kept, "value")]
    assert kept.limit == 3.0
    assert errors == [f"No plugin provides {Source.KIND}."]
    assert graph.dump() == saved


def test_missing_node_keeps_every_wire_into_a_trigger():
    class Gate(Counter):
        KIND = "test.gate"

    graph = Graph()
    gate = graph.add(Gate)
    for _ in range(2):
        graph.connect(graph.add(Pulse), "out", gate, "trigger")
    saved = graph.dump()
    missing = Graph(failed=[].append)
    missing.load(saved, [Pulse])
    assert missing.dump() == saved


def test_headless_load_raises_an_absent_plugin_and_an_unreadable_file():
    def read(_path: str):
        raise OSError("gone")

    class File(ld.Node):
        KIND = "test.file"
        value = ld.In(ld.DataType("Stored file", load_file=read))

    original = Graph()
    original.add(Source)
    editor = Graph(failed=[].append)
    editor.attach([editor.create_for_file(File, "value", "run.bin")])
    graph = Graph()
    with pytest.raises(RuntimeError, match=f"No plugin provides {Source.KIND}"):
        graph.load(original.dump(), [File])
    with pytest.raises(ValueError, match=r"File\.value: Cannot open run\.bin: gone"):
        graph.load(editor.dump(), [File])
    assert not graph.nodes
    graph.play()
    graph.flush()


def test_close_detaches_the_failure_callback_before_nodes_stop():
    class Stuck(ld.Node):
        def stop(self):
            raise ValueError("stuck")

    errors = []
    graph = play_graph(failed=errors.append)
    graph.add(Stuck)
    graph.close()
    assert not errors
    headless = play_graph()
    headless.add(Stuck)
    with pytest.raises(ValueError, match="stuck"):
        headless.close()


def test_saved_kind_survives_a_class_and_module_rename():
    original = Graph()
    original.add(Source)
    saved = original.dump()
    assert saved["version"] == 1
    assert saved["nodes"][0]["kind"] == "test.source"

    class Renamed(Source):
        __module__ = "different_module"
        KIND = "test.source"

    restored = Graph()
    (node,) = restored.load(saved, [Renamed])
    assert type(node) is Renamed
    assert restored.dump() == saved
    with pytest.raises(ValueError, match=r"\.Source and different_module.Renamed.*test\.source"):
        restored.load(saved, [Source, Renamed])
    assert restored.nodes == [node]


def test_concrete_node_must_declare_its_own_kind():
    class Undeclared(Source):
        pass

    graph = Graph()
    graph.add(Undeclared)
    with pytest.raises(ValueError, match="Undeclared must declare"):
        graph.dump()


@pytest.mark.parametrize("version", [{}, {"version": 2}, {"version": 1.0}, {"version": 99}])
def test_load_requires_the_current_graph_format(version: dict):
    with pytest.raises(ValueError, match="Expected graph format 1"):
        Graph().load({"nodes": [], "wires": []} | version, [])


def test_play_updates_nodes_in_order():
    """A stale value from before the pause fires nothing when the graph plays again."""
    graph = play_graph()
    both, source, above, counter = graph.add(Both), graph.add(Source), graph.add(Above), graph.add(Counter)
    graph.send(both, "b", value=True)
    graph.connect(source, "out", above, "value")
    graph.connect(above, "out", both, "a")
    graph.connect(both, "out", counter, "trigger")
    source.out = 5.0
    graph.flush()
    assert counter.count == 1
    graph.pause()
    graph.send(above, "limit", 9.0)
    graph.flush()
    graph.play()
    graph.flush()
    assert both.sent["out"] is False
    assert counter.count == 0


def test_stack_entry_moves():
    graph = play_graph()
    table = graph.add(Table)
    graph.push(table, "rows")
    graph.push(table, "rows")
    graph.move(table, "rows", 2, 0)
    assert table.stacks == {"rows": [2, 0, 1]}
    assert [(entry.index, entry.key) for entry in table.rows] == [(0, 2), (1, 0), (2, 1)]
    assert [entry.format_port("value") for entry in table.rows] == [
        "rows.2.value",
        "rows.0.value",
        "rows.1.value",
    ]


def test_flush_stops_at_its_time_limit():
    woke = threading.Event()
    graph = play_graph(wake=woke.set)
    source = graph.add(Source)
    graph.flush()
    for value in range(20000):
        source.out = float(value)
    woke.clear()
    graph.flush(0.001)
    assert not graph.pending.empty()
    assert woke.is_set()
    graph.flush()
    assert source.sent["out"] == 19999.0


class Broken(ld.Node):
    value = ld.In(ld.Number)

    def update(self, _ports: set[str]):
        raise RuntimeError("broken")


def test_repeated_failure_logs_once(caplog: pytest.LogCaptureFixture):
    errors = []
    graph = play_graph(failed=errors.append)
    broken = graph.add(Broken)
    for value in range(5):
        graph.send(broken, "value", float(value))
    graph.flush()
    assert errors == ["Broken: broken"]
    assert errors[0].node is broken
    assert caplog.messages == ["Broken.update failed"]


def test_failing_queued_work_reports_its_node_and_the_graph_carries_on():
    class Device(ld.Node):
        out = ld.Out(ld.Number)

        def publish(self, value: float):
            if value < 0:
                raise RuntimeError("device hiccup")
            self.out = value

    errors = []
    graph = play_graph(failed=errors.append)
    device = graph.add(Device)
    graph.flush()
    graph.queue(partial(device.publish, -1.0), device)
    graph.queue(partial(device.publish, 2.0), device)
    graph.flush()
    assert errors == ["Device: device hiccup"]
    assert errors[0].node is device
    assert device.sent["out"] == 2.0
    assert graph.flush_thread is None


def test_custom_input_that_raises_rejects_the_value():
    class Strict(ld.In):
        def receive(self, value: object):  # noqa: ARG002 - The input refuses every value.
            raise TypeError("bad receive")

    class Sink(ld.Node):
        KIND = "test.sink"
        value = Strict(ld.Number)

    errors = []
    graph = play_graph(failed=errors.append)
    sink = graph.add(Sink)
    sink.value = 1.0
    graph.flush()
    assert errors == ["Sink.value: bad receive"]
    assert sink.value == 0.0


def test_wire_reports_a_refused_value_once_until_the_input_takes_one(caplog: pytest.LogCaptureFixture):
    class Positive(ld.In):
        def receive(self, value: object) -> float:
            assert isinstance(value, float)
            if value < 0:
                raise ValueError(f"{self.name} expects a positive number.")
            return value

    class Sink(ld.Node):
        KIND = "test.sink"
        value = Positive(ld.Number)

    errors = []
    graph = play_graph(failed=errors.append)
    source, sink = graph.add(Source), graph.add(Sink)
    graph.connect(source, "out", sink, "value")
    for value in (-1.0, -2.0, -3.0):
        source.out = value
        graph.flush()
    assert errors == ["Sink.value expects a positive number."]
    assert len(caplog.records) == 1
    assert errors[0].node is sink
    assert (sink, "value input") in graph.copy_failures()

    source.out = 4.0
    graph.flush()
    assert sink.value == 4.0
    assert not graph.copy_failures()
    source.out = -1.0
    graph.flush()
    assert len(errors) == 2

    for _ in range(2):
        sink.value = -5.0
        graph.flush()
    assert len(errors) == 4
    assert sink.value == 4.0

    graph.disconnect(source, "out", sink, "value")
    assert not graph.copy_failures()
    graph.connect(source, "out", sink, "value")
    graph.flush()
    assert len(errors) == 5


class Log(ld.Node):
    value = ld.In(ld.Any)

    def __init__(self, graph: Graph):
        super().__init__(graph)
        self.seen = []

    def update(self, ports: set[str]):
        if "value" in ports:
            self.seen.append(self.value)


def test_wire_reports_each_change_between_type_and_value_errors():
    class Stream(ld.Node):
        out = ld.Out(ld.Any)

    class Sink(ld.Node):
        value = ld.In(ld.Number, low=0)

    errors = []
    graph = play_graph(failed=errors.append)
    stream, sink = graph.add(Stream), graph.add(Sink)
    graph.connect(stream, "out", sink, "value")
    for value in (-1, "a", "b", -1, 3):
        stream.out = value
        graph.flush()
    assert len(errors) == 3
    assert errors[0] == errors[2]
    assert errors[1] == "Sink.value: Text -> Number input mismatch"
    assert sink.value == 3
    assert not graph.copy_failures()


def test_each_value_from_one_update_gets_a_downstream_turn_in_order():
    class Twice(ld.Node):
        trigger = ld.In(ld.Trigger)
        out = ld.Out(ld.Number)

        def update(self, ports: set[str]):
            if "trigger" in ports:
                self.out = 1.0
                self.out = 2.0

    class Pair(ld.Node):
        value = ld.In(ld.Number, is_required=True)
        out = ld.Out(ld.Number)

        def update(self, ports: set[str]):
            if "value" in ports:
                self.out = self.value * 10 + 1
                self.out = self.value * 10 + 2

    graph = play_graph()
    twice, pair, log = graph.add(Twice), graph.add(Pair), graph.add(Log)
    graph.connect(twice, "out", pair, "value")
    graph.connect(pair, "out", log, "value")
    twice.trigger = True
    graph.flush()
    assert log.seen == [11, 12, 21, 22]


def test_update_that_yields_continues_after_downstream_and_gives_way_to_new_inputs():
    class Walk(ld.Node):
        sequence = ld.In(ld.List)
        out = ld.Out(ld.Any)
        closed = 0

        def update(self, _ports: set[str]) -> Generator[None]:
            try:
                for value in self.sequence or []:
                    self.out = value
                    yield
            except GeneratorExit:
                self.closed += 1
                raise

    graph = play_graph(failed=pytest.fail)
    walk, log = graph.add(Walk), graph.add(Log)
    graph.connect(walk, "out", log, "value")
    walk.sequence = [1, 2, 3]
    graph.flush()
    assert log.seen == [1, 2, 3]
    assert not graph.active_generators
    walk.sequence = [4, 5, 6]
    graph.flush(should_limit_to_pending=True)
    assert log.seen[-1] == 4
    assert walk in graph.active_generators
    walk.sequence = [7]
    graph.flush()
    assert log.seen == [1, 2, 3, 4, 5, 7]
    assert walk.closed == 1
    walk.sequence = [8, 9]
    graph.flush(should_limit_to_pending=True)
    graph.pause()
    assert not graph.active_generators
    assert walk.closed == 2
    graph.play()
    graph.flush()
    assert log.seen[-1] == 8


def test_latest_output_sends_only_its_newest_waiting_value():
    class Camera(ld.Node):
        out = ld.Out(ld.Number, should_keep_latest=True)

    graph = play_graph()
    camera, log = graph.add(Camera), graph.add(Log)
    graph.connect(camera, "out", log, "value")
    graph.flush()
    for frame in range(5):
        camera.out = float(frame)
    assert graph.pending.qsize() == 1
    graph.flush()
    assert log.seen == [4.0]


def flush_until(graph: Graph, is_done: Callable):
    deadline = time.monotonic() + 5
    while not is_done() and time.monotonic() < deadline:
        graph.flush()
        time.sleep(0.005)
    assert is_done()


def test_posted_work_runs_on_the_graph_thread_and_stops_with_its_node():
    class Device(ld.Node):
        out = ld.Out(ld.Number)
        threads: list[int]

        def publish(self, value: float):
            self.threads.append(threading.get_ident())
            self.out = value

    graph = play_graph()
    device = graph.add(Device)
    device.threads = []
    worker = threading.Thread(target=device.post, args=(device.publish, 1.0))
    worker.start()
    worker.join()
    graph.flush()
    assert device.sent["out"] == 1.0
    assert device.threads == [threading.get_ident()]
    device.post(device.publish, 2.0)
    graph.pause()
    graph.play()
    graph.flush()
    assert device.sent["out"] == 1.0


def test_background_work_hands_its_result_to_the_graph_thread_and_reports_a_failure():
    def reciprocal(value: float) -> float:
        if value == 0:
            raise ValueError("value must be nonzero")
        return 1 / value

    class Inverse(ld.Node):
        value = ld.In(ld.Number, is_required=True)
        out = ld.Out(ld.Number)

        def update(self, _ports: set[str]):
            self.run_in_background(partial(reciprocal, self.value), self.done)

        def done(self, quotient: float):
            self.out = quotient

    errors = []
    graph = play_graph(failed=errors.append)
    inverse = graph.add(Inverse)
    flush_until(graph, lambda: errors)
    assert errors == ["Inverse: value must be nonzero"]
    assert errors[0].node is inverse
    inverse.value = 4.0
    flush_until(graph, lambda: inverse.sent.get("out") == 0.25)
    assert not graph.copy_failures()
    graph.pause()
    assert inverse.background_executor is None


class Steps(ld.Node):
    """Sends each value of its sequence on a turn of its own."""

    sequence = ld.In(ld.List)
    out = ld.Out(ld.Any)

    def update(self, _ports: set[str]) -> Generator[None]:
        for value in self.sequence or []:
            self.out = value
            yield


class Slow(ld.Node):
    """Doubles each value on its worker thread once the gate opens. Keeps only the newest job."""

    value = ld.In(ld.Number, None)
    out = ld.Out(ld.Number)

    def __init__(self, graph: Graph):
        super().__init__(graph)
        self.gate = threading.Event()

    def update(self, _ports: set[str]):
        if self.value is not None:
            self.run_in_background(partial(self.double, self.value), self.done, should_keep_latest=True)

    def double(self, value: float) -> float:
        self.gate.wait(5)
        return value * 2

    def done(self, doubled: float):
        self.out = doubled


def test_update_that_yields_waits_for_background_work_downstream():
    graph = play_graph(failed=pytest.fail)
    steps, slow, log = graph.add(Steps), graph.add(Slow), graph.add(Log)
    graph.connect(steps, "out", slow, "value")
    graph.connect(slow, "out", log, "value")
    steps.sequence = [1.0, 2.0, 3.0]
    graph.flush()
    assert slow.value == 1.0
    assert graph.suspended_generators
    slow.gate.set()
    flush_until(graph, lambda: len(log.seen) == 3)
    assert log.seen == [2.0, 4.0, 6.0]
    assert not graph.active_generators
    assert not graph.suspended_generators


def test_held_update_gives_way_to_a_pause_new_inputs_and_a_removed_worker():
    graph = play_graph(failed=pytest.fail)
    steps, slow = graph.add(Steps), graph.add(Slow)
    graph.connect(steps, "out", slow, "value")
    try:
        steps.sequence = [1.0, 2.0]
        graph.flush()
        assert graph.suspended_generators
        graph.pause()
        assert not graph.suspended_generators
        assert not graph.active_generators
        graph.play()
        steps.sequence = [3.0, 4.0]
        graph.flush()
        assert slow.value == 3.0
        assert graph.suspended_generators
        steps.sequence = [5.0, 6.0]
        graph.flush()
        assert slow.value == 5.0
        assert graph.suspended_generators
        graph.remove(slow)
        graph.flush()
        assert not graph.active_generators
        assert not graph.suspended_generators
    finally:
        slow.gate.set()


def test_node_sets_the_choices_of_its_own_dropdown():
    class Pick(ld.Node):
        choice = ld.In(ld.Text, "a", choices=("a",))

    changed = []
    graph = Graph(changed=lambda node, port: changed.append((node, port)))
    first, second = graph.add(Pick), graph.add(Pick)
    first.set_choices("choice", ("x", "y"), "x")
    first.set_choices("choice", ("x", "y"))
    assert first.inputs["choice"].choices == ("x", "y")
    assert first.choice == "x"
    assert second.inputs["choice"].choices == ("a",)
    assert Pick.choice.choices == ("a",)
    assert changed == [(first, "choice")]


def test_text_input_takes_a_number_as_text_and_a_path_as_it_is():
    class Label(ld.Node):
        text = ld.In(ld.Text)

    class File(ld.Node):
        out = ld.Out(ld.Path)

    graph = play_graph(failed=pytest.fail)
    count, file, counted, named = graph.add(Source), graph.add(File), graph.add(Label), graph.add(Label)
    graph.connect(count, "out", counted, "text")
    graph.connect(file, "out", named, "text")
    count.out, file.out = 3.0, "data/run.csv"
    graph.flush()
    assert (counted.text, named.text) == ("3", "data/run.csv")
    count.out = 2.5
    graph.flush()
    assert counted.text == "2.5"
    assert graph.resolve(counted, "text") == ld.Text


def test_bounded_input_refuses_a_number_outside_its_bounds():
    class Level(ld.Node):
        value = ld.In(ld.Number, 0.5, low=0, high=1)

    errors = []
    graph = play_graph(failed=errors.append)
    level = graph.add(Level)
    level.value = 2.0
    graph.flush()
    assert level.value == 0.5
    assert errors == ["Level.value expects a number from 0 to 1, received 2."]


def test_union_keeps_the_color_of_its_first_type():
    assert (ld.Number | ld.Text).color == ld.Number.color


def test_union_loads_a_file_with_the_member_whose_filter_names_it():
    epochs = ld.DataType("Epoch file", load_file="epochs {}".format, file_filter="Epochs (*epo.fif);;All files (*)")
    averages = ld.DataType(
        "Average file",
        load_file="averages {}".format,
        file_filter="Averages (*ave.fif *ave.fif.gz);;All files (*)",
    )
    load = (epochs | averages).load_file
    assert load is not None
    assert load("run-ave.fif") == "averages run-ave.fif"
    assert load("RUN-AVE.FIF.GZ") == "averages RUN-AVE.FIF.GZ"
    assert load("run-epo.fif") == "epochs run-epo.fif"
    assert load("notes.txt") == "epochs notes.txt"


def test_dump_leaves_out_wire_values_and_names_files_below_its_folder(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    class Reader(ld.Node):
        KIND = "test.reader"
        path = ld.FileInput(".csv")

    monkeypatch.chdir(tmp_path)
    graph = play_graph()
    source, above, reader = graph.add(Source), graph.add(Above), graph.add(Reader)
    graph.connect(source, "out", above, "value")
    source.out = 9.0
    reader.path = "data/run.csv"
    graph.flush()
    graph.pause()
    assert above.value == 9.0
    saved = graph.dump(folder=tmp_path)
    assert saved["nodes"][1]["values"] == {"limit": 0.0}
    assert saved["nodes"][2]["values"] == {"path": "data/run.csv"}
    assert graph.dump()["nodes"][2]["values"] == {"path": reader.path}
    restored = Graph().load(saved, [Source, Above, Reader], folder=tmp_path / "moved")
    assert isinstance(restored[2], Reader)
    assert restored[2].path == str(tmp_path / "moved" / "data" / "run.csv")
    elsewhere = tmp_path / "graphs"
    saved = graph.dump(folder=elsewhere)
    restored = Graph().load(saved, [Source, Above, Reader], folder=elsewhere)
    assert isinstance(restored[2], Reader)
    assert restored[2].path == str(tmp_path / "data" / "run.csv")
