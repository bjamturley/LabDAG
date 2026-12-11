from __future__ import annotations

import sys
import threading

import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QComboBox

from labdag.graph import Graph
from labdag.plugins.default.system.console import SHELLS, Console
from labdag.ui.scene import Scene


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(SHELLS, "Bash", ((sys.executable,), "-I", "-"))
    ready = threading.Event()
    changes, errors = [], []
    graph = Graph(changed=lambda _node, port: changes.append(port), failed=errors.append)
    graph.wake = lambda: ready.set() if threading.get_ident() != graph.owner else None
    node = graph.add(Console)
    node.shell = "Bash"
    graph.play()
    yield graph, node, ready, changes, errors
    graph.pause()


def test_command_runs_on_trigger_and_publishes_results_before_done(rig: tuple):
    graph, node, ready, changes, errors = rig
    node.command = (
        "import sys\r\n"
        "sys.stdout.buffer.write('café'.encode())\r\n"
        "sys.stderr.buffer.write(b'diagnostic')\r\n"
        "sys.exit(7)"
    )
    graph.flush()
    assert node.process is None
    assert not node.sent
    node.trigger = True
    graph.flush(should_limit_to_pending=True)
    assert ready.wait(5)
    graph.flush()
    assert node.sent == {"stdout": "café", "stderr": "diagnostic", "exit_code": 7, "done": True}
    assert changes[-4:] == ["stdout", "stderr", "exit_code", "done"]
    assert not errors


def test_pause_stops_command_and_drops_its_result_after_replay(rig: tuple):
    graph, node, ready, _, errors = rig
    node.command = "import time\ntime.sleep(60)"
    node.trigger = True
    graph.flush()
    process = node.process
    node.shell = "Zsh"
    node.trigger = False
    node.trigger = True
    graph.flush()
    assert node.process is process
    assert errors.pop() == "Console: A command is already active."
    graph.pause()
    assert process.wait(timeout=5) != 0
    assert ready.wait(5)
    graph.play()
    graph.flush()
    assert node.sent == {}

    ready.clear()
    node.shell = "Bash"
    node.command = "print('next run')"
    node.trigger = False
    node.trigger = True
    graph.flush(should_limit_to_pending=True)
    assert ready.wait(5)
    graph.flush()
    assert node.sent["stdout"].splitlines() == ["next run"]
    assert node.sent["exit_code"] == 0
    assert not errors


@pytest.mark.usefixtures("app")
def test_shell_dropdown_controls_next_trigger_and_survives_reopen(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PATH", "")
    plugins = {"system": [Console]}
    scene = Scene(plugins)
    scene.add(Console, QPointF())
    graph = scene.graph
    (node,) = graph.nodes
    assert isinstance(node, Console)
    box = scene.node_items[node].fields[node, "shell"][0]
    assert isinstance(box, QComboBox)
    programs = {"Bash": "bash", "PowerShell": "pwsh or powershell", "WSL": "wsl.exe", "Zsh": "zsh"}
    assert [box.itemText(i) for i in range(box.count())] == list(programs)
    errors = []
    scene.failed.connect(errors.append)
    graph.play()
    for shell, executable in programs.items():
        box.textActivated.emit(shell)
        graph.flush()
        assert node.shell == shell
        assert not errors
        node.trigger = True
        node.trigger = False
        graph.flush()
        assert errors.pop() == f"Console: Cannot find {executable} on PATH."
        assert node.process is None
        assert not node.sent
    graph.pause()
    restored = Scene.from_data(plugins, scene.dump())
    (saved,) = restored.graph.nodes
    saved_box = restored.node_items[saved].fields[saved, "shell"][0]
    assert isinstance(saved_box, QComboBox)
    assert saved_box.currentText() == "Zsh"
