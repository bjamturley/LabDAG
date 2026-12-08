<p align="center">
  <img src="labdag/icons/app/node-dog.svg" alt="LabDAG app icon" width="96">
</p>

# LabDAG

[![CI](https://github.com/bjamturley/LabDAG/actions/workflows/ci.yml/badge.svg)](https://github.com/bjamturley/LabDAG/actions/workflows/ci.yml)

LabDAG is a Python dataflow workbench and editor. Plugins connect custom hardware and software to LabDAG. Python scripts can build and run graphs without the editor.

<p align="center">
  <img src="labdag/media/example.gif" alt="LabDAG example" width="80%">
</p>

## Install

LabDAG needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bjamturley/LabDAG.git
cd LabDAG
uv sync
uv run labdag
```

To open a canvas at launch, pass its `.dag` file:

```bash
uv run labdag experiment.dag
```

## Build your first graph

A graph holds nodes and the wires between them. A node computes outputs from its inputs, and a wire carries each new output value to an input. Wires run one way and never form a loop, which makes the graph a directed acyclic graph (DAG).

1. Right-click the canvas and choose **Generators → Timer**.
2. Right-click an empty spot and choose **Values → Number**.
3. Drag from the `out` port on the right side of `Timer` to the input port on the left side of `Number`.
4. Click play in the upper left. `Number` counts up once per second.

## Use the editor

The toolbar holds the play button on the left, the component menu in the center, and the file buttons on the right. The first line of the component menu lists the built-in node categories, and the second line lists the optional plugins.

| Action | Control |
| :--- | :--- |
| Add a node | Right-click the canvas, choose from the component menu, or press `Ctrl+F` to search by name. |
| Add a file | Drag a file onto the canvas to create a node that reads it. |
| Pan, zoom, and select | Drag the background to pan and scroll to zoom. Hold `Ctrl` and drag to select a group. |
| Run or pause | Click play in the upper left. A canvas opens paused. |
| Wire | Drag from one port to another. Drag a wire off its input to reroute or remove it. Drop a new wire on an empty spot to search for nodes that accept it. |
| Inspect a value | Hover a port or wire to see its type and latest value. Double-click it for a live preview. |
| Rename or recolor a node | Double-click its header to rename it, or right-click the header. |
| Delete | Press `Delete` or `Backspace`. |
| Bundle wires | Hold `Z` and drag across wires to tie them together. |
| Add a note | Press `N` to place a note at the pointer. Right-click it to recolor it, and drag its corner to scale it. |

Copy, cut, paste, undo, redo, and select all use the standard shortcuts, and `Ctrl+D` duplicates the selection. On macOS, press `⌘` in place of `Ctrl`.

The editor refuses a wire that closes a loop or joins incompatible types and shows the reason in the upper right.

### Chips

A chip packs a group of connected nodes into one reusable node. Select two or more connected nodes and click **Create Chip**. The chip shows each unwired port and each port that connects outside the chip. Right-click an unwired port to lock it and keep it off the chip. Double-click below a chip's header to edit its contents, and press `Escape` to return. Chips can hold other chips.

To reuse a chip on any canvas, select it and click **Save Chip**. The **Chips** list in the upper left then offers it. LabDAG keeps saved chips in your user data folder:

- Windows: `%LOCALAPPDATA%\LabDAG\chips`
- macOS: `~/Library/Application Support/LabDAG/chips`
- Linux: `~/.local/share/LabDAG/chips`

### Files

A `.dag` file stores a canvas: its nodes, wires, layout, node settings, and the values you enter in inputs. A file input stores the path to its file. Paths inside the canvas folder save as relative paths, so you can move the folder with its files.

After the first save, LabDAG saves the canvas after each edit. If an input holds a value that JSON cannot store, the editor names the node and input and keeps the previous file.

The `Python` and `Console` nodes run code from the canvas. Read a `.dag` file from another person before you play it.

## Built-in nodes

| Menu | Nodes |
| :--- | :--- |
| Values, Objects, Geometry | Hold numbers, text, colors, lists, arrays, records, tables, images, video, signals, shapes, and meshes. `Table` opens CSV, TSV, and SQLite files, and `Record` opens JSON files. |
| Generators, Events | Timers, stopwatches, waveforms, random values, buttons, delays, clocks, and schedulers |
| Functions | Arithmetic, type conversion, routing, statistical tests, and operations on arrays, text, tables, geometry, signals, and images. `Python` runs code that you type. |
| Logic | `IF` and the Boolean gates |
| System, Networking | Camera, microphone, serial port, console, dates and times, TCP, UDP, HTTP, and webhooks |
| Figures | Line, bar, and scatter plots, histograms, and heatmaps |
| Outputs | Speakers, notifications, email, and savers for tables, audio, images, video, and raw values. `Save Table` appends new rows to a CSV, SQLite, or XLSX file. `Save Video` streams incoming images, or the new frames of an image buffer, until a pause, disconnect, or path change. |

## Optional plugins

LabDAG includes five optional plugins. To turn one on, click **+** beside the component menu, then click **Enable** in the **Plugins** dialog. A plugin with missing packages offers **Install and enable** instead.

| Plugin | Purpose | Requires |
| :--- | :--- | :--- |
| Basler | Captures continuous or triggered frames from Basler cameras through `pypylon`. | `basler` extra |
| MATLAB | Calls a local `.m` function on each trigger. [Setup and example](docs/matlab-plugin.md) | MATLAB and its Engine for Python |
| MNE | Reads, cleans, epochs, and averages EEG and MEG recordings. [Walkthrough and node reference](docs/mne-plugin.md) | `mne` extra |
| MouseLite | Runs mouse detection, segmentation, pose estimation, and multi-animal tracking, live or offline. | `mouselite` extra |
| Ponemah | Streams live physiology parameters from DSI Ponemah over TCP. | No extra packages |

To install extras from the command line, name them in `uv sync`. Each `uv sync` removes the packages of every extra it does not name, so name each extra you use:

```bash
uv sync --extra mne --extra mouselite
```

MouseLite runs its model on an NVIDIA or Apple GPU when the machine has one and on the CPU otherwise. On Windows, `uv sync` installs the PyTorch build for NVIDIA GPUs, and `pip` installs the CPU build.

## Run graphs from Python

`import labdag` loads no Qt modules. The graph, the wire types, and nodes that only process data run without Qt. Nodes for figures, images, video, cameras, and serial ports use it.

### Build a graph

```python
import labdag as ld
from labdag.plugins.default.functions.arrays import Mean
from labdag.plugins.default.objects import List

graph = ld.Graph()
samples = graph.add(List)
mean = graph.add(Mean)
samples.size = 2
graph.connect(samples, "out", mean, "array")
graph.play()
try:
    graph.flush()
    for sample in (10, 20, 30):
        samples.append = sample
        graph.flush()
    print(mean.out)  # 25.0
finally:
    graph.pause()
```

`graph.add` creates a node and returns it. `graph.connect` wires an output to an input and raises `ValueError` if the wire would close a loop or join incompatible types. Each assignment to `samples.append` queues a value, and `graph.flush()` delivers it and runs the updates downstream. Import built-in node classes from the modules in [labdag/plugins/default](labdag/plugins/default).

### Open a saved canvas

```python
import json
import pathlib

import labdag as ld
from labdag.loader import load

path = pathlib.Path("experiment.dag")
classes = [cls for menu in load().values() for cls in menu]
graph = ld.Graph()
nodes = graph.load(json.loads(path.read_text(encoding="utf-8")), classes, path.parent)
```

`load()` imports every plugin and returns its node classes by menu. `graph.load` resolves relative file paths against the folder you pass. It raises if the canvas needs a plugin that did not load or a file that fails to open, and leaves the graph unchanged.

### How a graph runs

- The thread that creates a `Graph` owns it. Node callbacks run on that thread, and only that thread calls `flush()`.
- A new graph starts paused. A paused graph accepts input values and runs no updates. `play()` applies queued edits and calls `start()` on each node. `pause()` calls `stop()` on each node, cancels queued background jobs, and keeps every port value.
- Outside a flush, an assignment to an input queues the value. `flush()` delivers queued values, runs the updates that follow, and returns when no work remains.
- Without a `failed` callback, the graph raises a node's exception from the call that ran the node, usually `flush()`. Pass `Graph(failed=callback)` to receive each failure message and keep the graph running, as the editor does.

Worker and device threads deliver results after `flush()` returns. To wait for them, pass a `wake` callback. The graph calls it from any thread when work arrives:

```python
import threading

ready = threading.Event()
graph = ld.Graph(wake=ready.set)
# Add and connect nodes here.
graph.play()
while True:
    ready.wait()
    ready.clear()
    graph.flush()
```

## Write a plugin

A plugin is a Python module or package that defines node classes. Every built-in node uses the same API, so the modules in [labdag/plugins/default](labdag/plugins/default) show each pattern in use.

### Define a node

```python
import labdag as ld


class Calibrate(ld.Node):
    """Convert a raw sensor reading to physical units."""

    KIND = "lab_sensors.calibrate"
    raw = ld.In(ld.Number, None, is_required=True)
    gain = ld.In(ld.Number, 1.0, is_required=True)
    offset = ld.In(ld.Number, 0.0, is_required=True)
    out = ld.Out(ld.Number)

    def update(self, ports: set[str]) -> None:
        raw = self.require(Calibrate.raw)
        self.out = raw * self.require(Calibrate.gain) + self.require(Calibrate.offset)
```

- The docstring becomes the node's tooltip in the editor.
- `KIND` names the class in saved canvases. Use the form `plugin.name`, and keep it when you rename or move the class.
- `ld.In(type, default)` declares an input, and `ld.Out(type)` declares an output.
- A `None` default leaves an input empty until a value arrives. The graph skips `update` while a required input is empty.
- The graph calls `update(ports)` when inputs change. `ports` holds the names of the changed inputs.
- `self.require(Calibrate.raw)` returns the input's value with its declared type and raises if the input is empty.
- An assignment to `self.out` sends the value along every wire from `out`.

### Register the plugin

LabDAG finds plugins in `labdag/plugins` and in installed packages that declare a `labdag.plugins` entry point. Declare one in your package's `pyproject.toml`:

```toml
[project.entry-points."labdag.plugins"]
sensors = "lab_sensors"
```

The entry point name sets the menu for the plugin's nodes. Set `MENU` on a module to choose another menu for its nodes, or on a node class to choose one for that class.

Install the package into the LabDAG environment in editable mode, so your code changes take effect at the next launch:

```bash
uv pip install -e path/to/lab-sensors
uv run labdag
```

Click **+** beside the component menu and enable **Sensors**. `uv sync` removes packages that the LabDAG lockfile does not list, so install your plugin again after each `uv sync`.

### Test a plugin

`tests/test_contract.py` checks every node class that the loader finds, including the nodes of installed plugins. It checks docstrings, initialization, mutable state, the first update, port names, serialization, and thread cleanup.

```bash
uv run pytest tests/test_contract.py
```

The [plugin guide](docs/plugin-guide.md) shows a hardware node with a reader thread, a custom wire type with a live preview, and an interactive figure.

## Node reference

### Ports and types

- Read an input on a node for its current value. Assign to it to deliver a value, as a wire does.
- Read an output on a node for the last value it sent, or `None` before the first. Assign to it to send a value.
- Read a port on the class, as in `Calibrate.raw`, for the port object that `require` takes.
- `like="value"` puts an output on the row of its `value` input. An `Any` output with `like` also sends that input's wire type.
- `A | B` declares an input that accepts either type. The union keeps the first member's default and color and uses each member's file loader, encoder, and preview.
- A `Trigger` port carries pulses, which are events without a value. A trigger input reads `True` during its pulse and `False` after. `node.fire("name")` sends a pulse. A `Bool` input wired to a trigger output receives both levels.

`labdag` exports the built-in wire types `Any`, `Array`, `Bool`, `Color`, `List`, `Number`, `Path`, `Record`, `Text`, and `Trigger`. A `DataType` defines a wire's color, default value, text parsing, file loading, and serialization. A plugin can register a type, a Python class, an implicit wire cast, an explicit conversion, a port editor, or a preview. The [plugin guide](docs/plugin-guide.md#custom-wire-type-and-live-preview) shows each.

### Stacks

A `Stack` declares a set of ports that the user repeats as rows on the node, such as the columns of `Table`. Each row gets its own copy of the ports.

```python
class Total(ld.Node):
    """Add the value of every row."""

    KIND = "lab_sensors.total"
    terms = ld.Stack(value=ld.In(ld.Number))
    out = ld.Out(ld.Number)

    def update(self, ports: set[str]) -> None:
        self.out = sum(row.value for row in self.terms)
```

`self.terms` returns an `Entry` for each row in display order. Read or assign a row's ports as attributes, as in `row.value`. An entry keeps its `key` when the user moves the row, and `index` gives its current zero-based position. Inside `update`:

- `row.has_changed(ports, "value")` tells whether the row's `value` changed.
- `row.is_wired("value")` tells whether a wire feeds it.
- `row.input_type("value")` returns the type that arrives on it.

In a script, pass `row.port("value")` to `graph.connect` to wire a row.

### When `update` runs

- The graph updates a node after every node upstream of it.
- `ports` holds the names of changed inputs, the stack name when rows change, the port names of changed rows, and each name passed to `self.touch(name)`. A new node's first update can receive an empty set.
- While a required input is empty, the graph skips the update and drops the port names and trigger pulses it would receive.
- When an update sends a second value on the same output, the second value waits until downstream nodes process the first.
- An `update` that contains `yield` pauses at each `yield`. The graph resumes it after downstream updates and their background jobs finish. New input or a stopped node cancels it.
- The graph calls `start()` on play and `stop()` on pause or removal. Open devices in `start()` and close them in `stop()`. Call `self.touch()` in `start()` to request an update on resume.
- Wires pass Python object references. Copy an array or other mutable value before you change it in place.

### Threads

- `self.background(work, done)` runs `work()` on the node's worker thread, then calls `done(result)` on the graph thread during a later flush. Call it from the graph thread.
- `self.post(action, *args)` queues `action(*args)` for the graph thread. Any thread can call it, so a device thread uses it to hand over data. After a pause, the graph drops callbacks from the earlier run.

## Develop LabDAG

CI runs these commands on Windows for each push to `main` and each pull request:

```bash
uv sync --extra mne --extra basler
uv run ruff check
uv run ruff format --check
uv run pytest
```
