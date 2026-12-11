from __future__ import annotations

import csv
import os
import pathlib
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest

from labdag.graph import Graph
from labdag.plugins.default.objects import Table
from labdag.plugins.default.outputs import SaveTable
from labdag.plugins.matlab import ARRAY_CLASSES, MATLABFunction, copy_argument
from labdag.signals import Signal


def wait_for(graph: Graph, condition: Callable, timeout: int = 5):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "Timed out waiting for the MATLAB worker"
        graph.flush()
        time.sleep(0.002)


def fire(node: MATLABFunction):
    node.trigger = True
    node.trigger = False
    node.graph.flush()


@pytest.fixture
def rig(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(MATLABFunction)
    file = tmp_path / "peak_sample.m"
    file.write_text("function [peak, sample] = peak_sample(x)\n[peak, sample] = max(abs(x(:)))\nend")
    node.file = str(file)
    graph.play()
    graph.flush()
    yield graph, node, errors
    graph.pause()


class EngineModule(ModuleType):
    """Stands in for matlab.engine."""

    RejectedExecutionError: type[RuntimeError]
    start_matlab: Mock


class MatlabModule(ModuleType):
    """Stands in for the matlab package."""

    engine: EngineModule


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> EngineModule:
    class Array:
        def __init__(self, values: np.ndarray, *, size: tuple, is_complex: bool = False):
            assert np.iscomplexobj(values) == is_complex
            self.array = np.array(values).reshape(size, order="F")

        def tomemoryview(self) -> memoryview:
            return memoryview(self.array)

    matlab = MatlabModule("matlab")
    for name in set(ARRAY_CLASSES.values()):
        setattr(matlab, name, type(name, (Array,), {}))
    api = matlab.engine = EngineModule("matlab.engine")
    api.RejectedExecutionError = type("RejectedExecutionError", (RuntimeError,), {})
    engine = Mock()
    api.start_matlab = Mock(return_value=engine)
    engine.which.side_effect = lambda stem: str(Path(engine.cd.call_args.args[0]) / f"{stem}.m")
    engine.feval.return_value = Future()
    monkeypatch.setitem(sys.modules, "matlab", matlab)
    monkeypatch.setitem(sys.modules, "matlab.engine", api)
    return api


def test_peak_call_publishes_one_csv_row_and_reuses_engine(rig: tuple, sdk: EngineModule, tmp_path: pathlib.Path):
    graph, node, errors = rig
    engine = sdk.start_matlab.return_value
    table = graph.add(Table)
    writer = graph.add(SaveTable)
    writer.path = str(tmp_path / "peaks.csv")
    graph.flush()
    graph.connect(table, "out", writer, "table")
    graph.push(table, "columns")
    graph.push(node, "returns")
    for i, label in enumerate(("peak", "sample")):
        graph.connect(node, f"returns.{i}.out", table, f"columns.{i}.value")
        table.columns[i].label = label
    block = np.array([-2, 5, -7, 4], dtype=np.float32)
    node.arguments[0].value = block
    graph.flush()
    sdk.start_matlab.assert_not_called()
    fire(node)
    assert node.sent["busy"]
    block[:] = 0
    fire(node)
    assert len(errors) == 1
    assert "busy" in errors.pop()
    graph.move(node, "returns", 1, 0)
    wait_for(graph, lambda: engine.feval.called)
    (name, argument), flags = engine.feval.call_args
    assert name == "peak_sample"
    assert flags == {"background": True, "nargout": 2}
    assert type(argument).__name__ == "single"
    np.testing.assert_array_equal(argument.array, [[-2], [5], [-7], [4]])
    engine.feval.return_value.set_result((7.0, 3.0))
    wait_for(graph, lambda: not node.sent["busy"])
    assert node.sent["done"]
    graph.pop(node, "arguments", 0)
    graph.pop(node, "returns", 0)
    graph.pop(node, "returns", 1)
    engine.feval.return_value = Future()
    engine.feval.return_value.set_result(None)
    fire(node)
    wait_for(graph, lambda: not node.sent["busy"])
    engine.feval.assert_called_with("peak_sample", nargout=0, background=True)
    sdk.start_matlab.assert_called_once()
    graph.pause()
    wait_for(graph, lambda: engine.quit.called)
    with Path(writer.path).open() as stream:
        assert list(csv.DictReader(stream)) == [{"peak": "7.0", "sample": "3.0"}]
    assert not errors


@pytest.mark.parametrize("change", ["pause", "remove"])
def test_stopped_call_cancels_off_thread_and_cannot_publish_after_restart(rig: tuple, sdk: EngineModule, change: str):
    graph, node, errors = rig
    engine = sdk.start_matlab.return_value
    pending = engine.feval.return_value
    pending.set_running_or_notify_cancel()
    canceled = threading.Event()
    pending.cancel = Mock(side_effect=lambda: canceled.set() or False)
    node.arguments[0].value = 1
    fire(node)
    wait_for(graph, lambda: engine.feval.called)
    if change == "pause":
        graph.pause()
        graph.play()
    else:
        wires = graph.remove(node)
        graph.readmit([node], wires)
    graph.flush()
    assert not node.sent["busy"]
    assert canceled.wait(5)
    assert not engine.quit.called
    pending.set_exception(RuntimeError("stale error"))
    wait_for(graph, lambda: engine.quit.called)
    assert not errors
    assert "done" not in node.sent
    assert "returns.0.out" not in node.sent
    engine.feval.return_value = Future()
    engine.feval.return_value.set_result(12)
    fire(node)
    wait_for(graph, lambda: node.sent.get("done"))
    assert node.sent["returns.0.out"] == 12
    assert sdk.start_matlab.call_count == 2


def test_failures_preserve_returns_and_allow_retry(rig: tuple, sdk: EngineModule):
    graph, node, errors = rig
    engine = sdk.start_matlab.return_value
    graph.push(node, "returns")
    node.arguments[0].value = True
    engine.feval.return_value.set_result((4, False))
    fire(node)
    wait_for(graph, lambda: node.sent.get("done"))
    pulses = []
    graph.changed = lambda who, port: pulses.append(port) if who is node else None
    for bad in ({"column": 3}, [1, 2]):
        engine.feval.return_value = Future()
        engine.feval.return_value.set_result((8, bad))
        fire(node)
        wait_for(graph, lambda: not node.sent["busy"])
        assert "Return value 2" in errors.pop()
        assert node.sent["returns.0.out"] == 4
    engine.feval.return_value = Future()
    fire(node)
    graph.pop(node, "returns", 1)
    graph.push(node, "returns", 1)
    engine.feval.return_value.set_result((9, True))
    wait_for(graph, lambda: not node.sent["busy"])
    assert "return row" in errors.pop()
    assert "returns.0.out" not in pulses
    engine.feval.return_value = Future()
    engine.feval.return_value.set_exception(sdk.RejectedExecutionError("engine terminated"))
    fire(node)
    wait_for(graph, lambda: not node.sent["busy"])
    assert "engine terminated" in errors.pop()
    assert "done" not in pulses
    engine.feval.return_value = Future()
    engine.feval.return_value.set_result(("ready", 1 + 2j))
    fire(node)
    wait_for(graph, lambda: not node.sent["busy"])
    assert pulses[-2:] == ["busy", "done"]
    assert sdk.start_matlab.call_count == 2
    np.testing.assert_array_equal(node.sent["returns.1.out"], [[1 + 2j]])
    assert node.sent["returns.0.out"] == "ready"
    assert not errors


def test_file_and_argument_errors_before_startup(rig: tuple, sdk: EngineModule):
    _, node, errors = rig
    for value, message in [(None, "argument 1"), (np.array([object()]), "dtype"), (2**63, "int64")]:
        node.arguments[0].value = value
        fire(node)
        assert message in errors.pop()
    node.file = "missing.m"
    fire(node)
    assert "missing.m" in errors.pop()
    sdk.start_matlab.assert_not_called()
    assert not node.sent["busy"]
    assert "done" not in node.sent


def test_startup_lookup_and_function_failures_allow_retry(rig: tuple, sdk: EngineModule, tmp_path: pathlib.Path):
    graph, node, errors = rig
    engine = sdk.start_matlab.return_value
    sdk.start_matlab.side_effect = [RuntimeError("license unavailable"), engine]
    node.arguments[0].value = 42
    fire(node)
    wait_for(graph, lambda: errors)
    assert "license unavailable" in errors.pop()
    assert not node.sent["busy"]
    engine.which.side_effect = [str(tmp_path / "other" / "peak_sample.m"), node.file, node.file]
    fire(node)
    wait_for(graph, lambda: errors)
    assert "MATLAB resolved" in errors.pop()
    engine.feval.assert_not_called()
    engine.feval.return_value.set_exception(RuntimeError("bad sample"))
    fire(node)
    wait_for(graph, lambda: errors)
    assert "peak_sample.m: bad sample" in errors.pop()
    assert "done" not in node.sent
    engine.feval.return_value = Future()
    engine.feval.return_value.set_result(42)
    fire(node)
    wait_for(graph, lambda: node.sent.get("done"))
    assert sdk.start_matlab.call_count == 2
    assert node.sent["returns.0.out"] == 42


def test_saved_graph_opens_without_matlab_and_reports_setup_on_trigger(rig: tuple, monkeypatch: pytest.MonkeyPatch):
    graph, node, errors = rig
    monkeypatch.setitem(sys.modules, "matlab", None)
    monkeypatch.delitem(sys.modules, "matlab.engine", raising=False)
    table = graph.add(Table)
    graph.push(node, "returns")
    graph.move(node, "returns", 1, 0)
    graph.connect(node, "returns.1.out", table, "columns.0.value")
    saved = graph.dump()
    graph.pause()
    reopened = Graph(failed=errors.append)
    copy, _ = reopened.load(saved, [MATLABFunction, Table])
    assert isinstance(copy, MATLABFunction)
    reopened.play()
    try:
        reopened.flush()
        assert copy.file == node.file
        assert reopened.dump()["wires"] == saved["wires"]
        assert copy.stacks["returns"] == [1, 0]
        assert not errors
        copy.arguments[0].value = 3
        fire(copy)
        wait_for(reopened, lambda: errors)
        assert "Cannot start MATLAB" in errors[0]
        assert "mathworks.com" in errors[0]
        assert not copy.sent["busy"]
        assert "done" not in copy.sent
    finally:
        reopened.pause()


def test_array_returns_keep_matlab_dimensions_dtype_and_storage(rig: tuple, sdk: EngineModule):
    graph, node, errors = rig
    engine = sdk.start_matlab.return_value

    def echo(_name: str, value: object, **_kwargs: object) -> Future:
        reply = Future()
        reply.set_result(value)
        return reply

    engine.feval.side_effect = echo
    for original in (
        np.arange(24, dtype=np.uint64).reshape(2, 3, 4)[:, ::-1],
        np.array([[True, False]]),
        np.array([[2 - 3j], [4j]], dtype=np.complex64),
        np.empty((0, 3), dtype=np.int8),
        np.array(2**64 - 1, dtype=np.uint64),
    ):
        node.arguments[0].value = original
        fire(node)
        wait_for(graph, lambda: not node.sent["busy"])
        returned = node.sent["returns.0.out"]
        expected = original.reshape(1, 1) if not original.ndim else original
        np.testing.assert_array_equal(returned, expected, strict=True)
        assert returned.flags.owndata
    assert not errors


def test_signal_argument_supplies_its_samples_as_a_column():
    column = copy_argument(Signal(np.array([0.5, -0.5]), 1000), 1)
    np.testing.assert_array_equal(column, np.array([[0.5], [-0.5]], np.float32), strict=True)


@pytest.mark.skipif(os.getenv("LABDAG_TEST_MATLAB") != "1", reason="requires licensed MATLAB")
def test_licensed_engine(rig: tuple, tmp_path: pathlib.Path):
    graph, node, errors = rig
    graph.push(node, "returns")
    node.arguments[0].value = np.array([-2, 5, -7, 4])
    for _ in range(2):
        fire(node)
        wait_for(graph, lambda: not node.sent["busy"], timeout=120)
        assert not errors
        assert (node.sent["returns.0.out"], node.sent["returns.1.out"]) == (7, 3)
    file = tmp_path / "round_trip.m"
    file.write_text("function y = round_trip(x)\ny = x\nend")
    node.file = str(file)
    graph.pop(node, "returns", 1)
    for value in (
        np.arange(6, dtype=np.uint32).reshape(2, 3),
        np.array([1, 2], dtype=np.float32),
        np.array([[True, False]]),
        np.array([[1 + 2j, 3j]], dtype=np.complex64),
        np.empty((0, 3), dtype=np.float64),
    ):
        node.arguments[0].value = value
        fire(node)
        wait_for(graph, lambda: not node.sent["busy"], timeout=30)
        assert not errors
        expected = value[:, None] if value.ndim == 1 else value
        np.testing.assert_array_equal(node.sent["returns.0.out"], expected, strict=True)
