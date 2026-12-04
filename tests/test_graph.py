import datetime
import json
import threading

import numpy as np
import pytest

import labdag as ld
from labdag.graph import Graph


def playing(**hooks):
    graph = Graph(**hooks)
    graph.play()
    return graph


class Source(ld.Node):
    out = ld.Out(ld.Number)


class Above(ld.Node):
    value = ld.In(ld.Number)
    limit = ld.In(ld.Number)
    out = ld.Out(ld.Bool)

    def update(self, ports):
        self.out = self.value > self.limit


class Both(ld.Node):
    a = ld.In(ld.Bool)
    b = ld.In(ld.Bool)
    out = ld.Out(ld.Bool)

    def update(self, ports):
        self.out = self.a and self.b


class Counter(ld.Node):
    trigger = ld.In(ld.Trigger)

    def start(self):
        self.count = 0

    def update(self, ports):
        self.count += "trigger" in ports


def test_value_flows_downstream():
    graph = playing()
    source, above = graph.add(Source), graph.add(Above)
    graph.connect(source, "out", above, "value")
    source.out = 5.0
    graph.flush()
    assert above.value == 5.0
    assert above.sent["out"] is True


def test_new_link_delivers_latest_state():
    graph = playing()
    source, above = graph.add(Source), graph.add(Above)
    source.out = 5.0
    graph.flush()
    graph.connect(source, "out", above, "value")
    graph.flush()
    assert above.value == 5.0


def test_link_replay_respects_queued_edits_and_newer_emissions():
    graph = playing()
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
    graph = playing()
    source, low, high, relay, both, counter = (
        graph.add(cls) for cls in (Source, Above, Above, Both, Both, Counter)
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
    graph = playing()
    counter = graph.add(Counter)
    for value in (True, True, False, True):
        graph.send(counter, "trigger", value)
    graph.flush()
    assert counter.count == 2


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

        def update(self, ports):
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
    graph = playing()
    source, both, either = graph.add(Source), graph.add(Both), graph.add(Either)
    graph.connect(source, "out", either, "value")
    with pytest.raises(ValueError, match="Bool -> Number or Text input mismatch"):
        graph.connect(both, "out", either, "value")


def test_type_joined_with_any_accepts_every_type_and_reads_text():
    kind = ld.Number | ld.Text | ld.Any
    assert all(kind.accepts(other) for other in (ld.Bool, ld.Array, ld.List, DATE))
    assert kind.parse("2.5") == 2.5 and kind.parse("run") == "run"
    assert ld.List.accepts(ld.Array) and not ld.Array.accepts(ld.List)


def test_new_node_updates_once_when_the_graph_plays():
    updated = []
    graph = Graph(updated=updated.append)
    table = graph.add(Table)
    graph.play()
    graph.flush()
    assert table.calls == [{"rows"}] and updated == [table]
    graph.send(table, "rows.0.value", 3.0)
    graph.flush()
    assert table.calls[1:] == [{"rows.0.value"}] and updated == [table, table]


def test_port_cannot_take_a_name_that_a_node_uses():
    with pytest.raises(TypeError, match="Shadow has a port named values"):

        class Shadow(ld.Node):
            values = ld.Stack(value=ld.In(ld.Number))


def test_connect_rejects_type_mismatch_and_loop():
    graph = playing()
    source, a, b = graph.add(Source), graph.add(Both), graph.add(Both)
    with pytest.raises(ValueError, match="Number -> Bool input mismatch"):
        graph.connect(source, "out", a, "a")
    graph.connect(a, "out", b, "a")
    with pytest.raises(ValueError):
        graph.connect(b, "out", a, "a")
    assert graph.links == [(a, "out", b, "a")]


def test_rejected_replacement_preserves_port_queries_and_delivery():
    graph = playing()
    source, wrong, target = graph.add(Source), graph.add(Both), graph.add(Above)
    graph.connect(source, "out", target, "value")
    replacement = [(wrong, "out", target, "value")]
    assert graph.resolve(target, "value", replacement) == ld.Bool
    with pytest.raises(ValueError, match="Bool -> Number input mismatch"):
        graph.connect(*replacement[0])
    assert graph.sources(target, "value") == [(source, "out")]
    assert graph.resolve(target, "value") == ld.Number
    source.out = 7.0
    wrong.out = True
    graph.flush()
    assert target.value == 7.0


def test_remove_unlinks_node():
    graph = playing()
    source, above = graph.add(Source), graph.add(Above)
    graph.connect(source, "out", above, "value")
    graph.remove(source)
    assert graph.links == []
    assert graph.nodes == [above]


def test_remove_nodes_keeps_graph_intact_on_type_mismatch():
    class Forward(ld.Node):
        pulse = ld.In(ld.Trigger)
        out = ld.Out(ld.Any, like="pulse")

    class Sink(ld.Node):
        value = ld.In(ld.DataType("Pulse only", takes=(ld.Trigger,)))

    graph = Graph()
    pulse, switch, forward, sink = (graph.add(cls) for cls in (Pulse, Both, Forward, Sink))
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

    def read(path):
        opened.append(path)
        return path

    binary = ld.DataType("Binary", load_file=read)

    class Feed(ld.Node):
        out = ld.Out(binary)

    class File(ld.Node):
        value = ld.In(binary)

    graph = playing()
    source, removed, kept = (graph.add(cls) for cls in (Feed, File, File))
    graph.set_file(removed, "value", "first")
    graph.set_file(kept, "value", "second")
    source.out = "live"
    graph.flush()
    for sink in (removed, kept):
        graph.connect(source, "out", sink, "value")
    opened.clear()
    links = graph.remove(source, removed)
    graph.flush()
    assert opened == ["second"] and kept.value == "second"
    graph.readmit([source, removed], links)
    graph.flush()
    assert kept.value == removed.value == "live"


def test_other_thread_emits_through_wake():
    woke = threading.Event()
    graph = playing(wake=woke.set)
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

    def update(self, ports):
        self.updates += 1
        self.out = self.value


def test_readmit_takes_a_removed_node_back_with_links_that_deliver():
    graph = playing()
    source, passes, both = graph.add(Source), graph.add(Pass), graph.add(Both)
    graph.connect(source, "out", passes, "value")
    source.out = 5.0
    graph.flush()
    links = list(graph.links)
    graph.remove(source)
    assert passes.value is None
    graph.connect(passes, "out", both, "a")
    with pytest.raises(ValueError, match="Number -> Bool input mismatch"):
        graph.readmit([source], links)
    assert graph.nodes == [passes, both] and graph.links == [(passes, "out", both, "a")]
    graph.disconnect(passes, "out", both, "a")
    graph.readmit([source], links)
    graph.flush()
    assert graph.nodes == [passes, both, source] and graph.links == links
    assert passes.value == 5.0


def test_output_like_input_sends_the_type_that_input_receives():
    graph = playing()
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
    graph = playing(failed=errors.append)
    source, counter, arrays, both = (graph.add(cls) for cls in (Dynamic, Counter, Arrays, Both))
    graph.connect(source, "out", counter, "trigger")
    graph.connect(source, "out", arrays, "value")
    source.out = np.array([1, 2])
    graph.flush()
    graph.connect(source, "out", both, "a")
    graph.flush()
    np.testing.assert_array_equal(arrays.value, [1, 2])
    assert counter.count == 0 and both.a is False
    assert errors == [
        "Counter.trigger: Array -> Trigger input mismatch",
        "Both.a: Array -> Bool input mismatch",
    ]
    source.out = np.bool_(True)
    source.out = True
    graph.flush()
    assert counter.count == 1 and both.a
    assert len(errors) == 4 and errors[-1] == "Arrays.value: Bool -> Array input mismatch"


@pytest.mark.parametrize("value", [{"ready": True}, type("Bool", (), {})()])
def test_unregistered_values_only_reach_compatible_inputs(value):
    class Dynamic(ld.Node):
        out = ld.Out(ld.Any)

    errors = []
    graph = playing(failed=errors.append)
    source, counter, both, passes = (graph.add(cls) for cls in (Dynamic, Counter, Both, Pass))
    graph.connect(source, "out", counter, "trigger")
    graph.connect(source, "out", passes, "value")
    source.out = value
    graph.flush()
    graph.connect(source, "out", both, "a")
    graph.flush()
    assert passes.value is value and counter.count == 0 and both.a is False
    name = type(value).__name__
    assert errors == [
        f"Counter.trigger: {name} -> Trigger input mismatch",
        f"Both.a: {name} -> Bool input mismatch",
    ]
    source.out = True
    graph.flush()
    assert counter.count == 1 and both.a is True
    source.out = None
    graph.flush()
    assert both.a is None and len(errors) == 2


def test_input_without_a_value_of_its_own_holds_what_its_link_delivers():
    graph = playing()
    source, other, passes = graph.add(Source), graph.add(Source), graph.add(Pass)
    source.out = 5.0
    graph.flush()
    assert passes.updates == 1
    graph.connect(source, "out", passes, "value")
    graph.flush()
    assert passes.value == 5.0 and passes.updates == 2
    graph.pause()
    graph.play()
    graph.flush()
    assert passes.value == 5.0 and passes.sent["out"] == 5.0
    graph.connect(other, "out", passes, "value")
    graph.flush()
    assert passes.value is None
    graph.connect(source, "out", passes, "value")
    graph.disconnect(source, "out", passes, "value")
    assert passes.value is None


class Pulse(ld.Node):
    out = ld.Out(ld.Trigger)


def test_trigger_wire_starts_low_on_connect_and_load():
    class Enabled(ld.Node):
        enabled = ld.In(ld.Bool, True)

        def start(self):
            self.initial = self.enabled

        def update(self, ports):
            updates.append(self.enabled)

    updates = []
    graph = playing()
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
    reopened = playing()
    _, target = reopened.load(saved, [Pulse, Enabled])
    assert target.initial is False

    paused = Graph()
    pulse, target = paused.add(Pulse), paused.add(Enabled)
    target.enabled = True
    paused.connect(pulse, "out", target, "enabled")
    paused.play()
    assert target.initial is False


def test_each_value_from_trigger_output_fires():
    graph = playing()
    pulse, counter = graph.add(Pulse), graph.add(Counter)
    graph.connect(pulse, "out", counter, "trigger")
    for _ in range(3):
        pulse.out = True
    graph.flush()
    assert counter.count == 3


def test_bool_input_is_true_for_one_update_at_each_value_of_a_trigger_output():
    graph = playing()
    pulse, both, counter = graph.add(Pulse), graph.add(Both), graph.add(Counter)
    graph.connect(pulse, "out", both, "b")
    graph.connect(both, "out", counter, "trigger")
    for _ in range(2):
        pulse.out = True
    graph.flush()
    assert counter.count == 0 and both.b is False
    graph.send(both, "a", True)
    for _ in range(3):
        pulse.out = True
    graph.flush()
    assert counter.count == 3 and both.b is False and both.sent["out"] is False
    late = graph.add(Both)
    graph.connect(pulse, "out", late, "a")
    graph.flush()
    assert late.a is False


def test_bool_inputs_from_one_pulse_fall_together():
    class Different(Both):
        def update(self, ports):
            self.out = self.a != self.b

    graph = playing()
    pulse, different, counter = (graph.add(cls) for cls in (Pulse, Different, Counter))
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

        def update(self, ports):
            if "trigger" in ports:
                self.out = True

    graph = playing()
    source, receiver, counter = (graph.add(cls) for cls in (Pulse, Relay, Counter))
    for _ in range(3):
        branch = graph.add(Relay)
        graph.connect(source, "out", branch, "trigger")
        graph.connect(branch, "out", receiver, "trigger")
    graph.connect(receiver, "out", counter, "trigger")
    source.out = True
    graph.flush()
    assert counter.count == 3


def test_trigger_input_takes_many_links_and_each_fires_on_its_own_turn():
    graph = playing()
    pulse, low, high, counter = (graph.add(cls) for cls in (Pulse, Above, Above, Counter))
    for source in (pulse, low, high):
        graph.connect(source, "out", counter, "trigger")
    graph.connect(pulse, "out", counter, "trigger")
    assert len(graph.links) == 3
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
    assert graph.links == [(high, "out", counter, "trigger"), (pulse, "out", counter, "trigger")]


def test_link_carries_only_the_values_that_its_output_sends():
    carried = []
    graph = playing(carried=carried.append)
    source, above, counter = graph.add(Source), graph.add(Above), graph.add(Counter)
    graph.send(above, "limit", 9.0)
    source.out = 5.0
    graph.flush()
    graph.connect(source, "out", above, "value")
    graph.connect(above, "out", counter, "trigger")
    graph.flush()
    assert above.value == 5.0 and carried == []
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

    def update(self, ports):
        if "trigger" in ports:
            self.value = 42.0
        else:
            self.out = self.value


class Sample(ld.Node):
    value = ld.In(ld.Number)
    trigger = ld.In(ld.Trigger)

    def start(self):
        self.seen = []

    def update(self, ports):
        if "trigger" in ports:
            self.seen.append(self.value)


def test_node_that_assigns_its_input_sends_within_the_same_flush_step():
    graph = playing()
    pulse, stamp, sample = graph.add(Pulse), graph.add(Stamp), graph.add(Sample)
    graph.connect(pulse, "out", stamp, "trigger")
    graph.connect(pulse, "out", sample, "trigger")
    graph.connect(stamp, "out", sample, "value")
    pulse.out = True
    graph.flush()
    assert sample.seen == [42.0]


class Table(ld.Node):
    rows = ld.Stack(value=ld.In(ld.Number, 2.0), out=ld.Out(ld.Number))

    def start(self):
        self.calls = []

    def update(self, ports):
        self.calls.append(ports)
        for row in self.rows:
            row.out = row.value * 10


def test_stack_grows_and_shrinks():
    graph = playing()
    table, above = graph.add(Table), graph.add(Above)
    graph.push(table, "rows")
    graph.flush()
    assert table.stacks == {"rows": [0, 1]}
    assert [row.value for row in table.rows] == [2.0, 2.0]
    table.rows[1].value = 3.0
    graph.connect(table, "rows.0.out", above, "value")
    graph.connect(table, "rows.1.out", above, "limit")
    graph.flush()
    assert (above.value, above.limit) == (20.0, 30.0)
    graph.pop(table, "rows", 0)
    graph.flush()
    assert table.stacks == {"rows": [1]}
    assert graph.links == [(table, "rows.1.out", above, "limit")]
    assert set(table.inputs) == {"rows.1.value"} and set(table.outputs) == {"rows.1.out"}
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


DATE = ld.DataType("Date", datetime.date(1970, 1, 1), parse=datetime.date.fromisoformat, encode=str)


class Day(ld.Node):
    value = ld.In(DATE)


def test_invalid_data_from_a_custom_encoder_fails_to_save():
    class Invalid(ld.Node):
        value = ld.In(ld.DataType("Invalid", 0, encode=lambda value: {"x": np.int64(value)}))

    graph = Graph()
    graph.add(Invalid)
    with pytest.raises(TypeError, match="not JSON serializable"):
        json.dumps(graph.dump())


def test_dump_and_load_restore_the_graph():
    graph = playing()
    _, above, table, day = (graph.add(cls) for cls in (Source, Above, Table, Day))
    graph.push(table, "rows")
    graph.pop(table, "rows", 0)
    graph.send(table, "rows.1.value", 7.0)
    graph.send(above, "limit", 3.0)
    graph.send(day, "value", datetime.date(2026, 12, 1))
    graph.connect(table, "rows.1.out", above, "value")
    graph.flush()
    graph.send(above, "value", np.arange(3))
    graph.flush()
    saved = json.loads(json.dumps(graph.dump()))
    assert "value" not in saved["nodes"][1]["values"]

    copy = playing()
    copy.load(saved, [Source, Above, Table, Day])
    copy.flush()
    _, above, table, day = copy.nodes
    assert [type(node) for node in copy.nodes] == [Source, Above, Table, Day]
    assert table.stacks == {"rows": [1]}
    assert copy.links == [(table, "rows.1.out", above, "value")]
    assert (above.value, above.limit) == (70.0, 3.0)
    assert day.value == datetime.date(2026, 12, 1)
    part = copy.dump([above])
    assert len(part["nodes"]) == 1 and part["links"] == []
    pair = copy.load(copy.dump([table, above]), [Above, Table])
    assert copy.links[-1] == (pair[0], "rows.1.out", pair[1], "value") and len(copy.nodes) == 6


def test_paused_graph_takes_values_but_moves_none():
    graph = Graph()
    source, above, counter = graph.add(Source), graph.add(Above), graph.add(Counter)
    graph.connect(source, "out", above, "value")
    graph.connect(above, "out", counter, "trigger")
    graph.send(above, "limit", -1.0)
    source.out = 5.0
    graph.flush()
    assert above.limit == -1.0
    assert above.value == 0.0 and above.sent == {}
    graph.play()
    graph.flush()
    assert above.sent == {"out": True}
    assert counter.count == 1
    graph.pause()
    source.out = -5.0
    graph.flush()
    assert above.value == 0.0


def test_restart_drops_queued_pulses_and_keeps_manual_state():
    graph = playing()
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
    assert above.sent == {"out": True} and passes.updates == 1
    graph.pause()
    graph.play()
    graph.flush()
    assert above.sent == {"out": True} and passes.value is True and passes.updates == 0
    graph.pause()
    graph.send(above, "limit", 5.0)
    graph.flush()
    assert above.sent == {"out": True}
    graph.play()
    graph.flush()
    assert above.sent == {"out": False} and passes.value is False and passes.updates == 1
    graph.remove(source)


def test_load_rejects_a_node_outside_the_plugin_catalog():
    original = Graph()
    original.add(Source)
    with pytest.raises(ValueError, match="Unknown node kind"):
        Graph().load(original.dump(), [Counter])


def test_play_updates_nodes_in_order():
    """A stale value from before the pause fires nothing when the graph plays again."""
    graph = playing()
    both, source, above, counter = (graph.add(cls) for cls in (Both, Source, Above, Counter))
    graph.send(both, "b", True)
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
    graph = playing()
    table = graph.add(Table)
    graph.push(table, "rows")
    graph.push(table, "rows")
    graph.move(table, "rows", 2, 0)
    assert table.stacks == {"rows": [2, 0, 1]}
    assert [row.prefix for row in table.rows] == ["rows.2", "rows.0", "rows.1"]


def test_flush_stops_at_its_time_limit():
    woke = threading.Event()
    graph = playing(wake=woke.set)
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

    def update(self, ports):
        raise RuntimeError("broken")


def test_repeated_failure_logs_once(caplog):
    graph = playing()
    broken = graph.add(Broken)
    for value in range(5):
        graph.send(broken, "value", float(value))
    graph.flush()
    assert len(caplog.records) == 1
