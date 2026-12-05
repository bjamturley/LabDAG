<p align="center">
  <img src="labdag/icons/app/node-dog.svg" alt="LabDAG app icon" width="96">
</p>

# LabDAG

[![CI](https://github.com/bjamturley/LabDAG/actions/workflows/ci.yml/badge.svg)](https://github.com/bjamturley/LabDAG/actions/workflows/ci.yml)

LabDAG is a Python dataflow research workbench. Because all functionality lives as simple Python modules, writing plugins for custom hardware and software is a breeze. LabDAG comes with several third-party integrations available.

It also plays very friendly with your AI coding agent of choice for simple iteration. All key functions are exposed for headless development.

## Why LabDAG

Research rigs combine cameras, physiology streams, audio hardware, and custom analysis scripts. LabDAG keeps the entire stack in Python with a friendly UI.

| Capability | LabDAG |
| :--- | :--- |
| Custom devices | One `.py` file that subclasses `Node` and calls NumPy or a vendor SDK directly |
| Data types | NumPy arrays, tables, signals, images, video, and geometry |
| Dynamic channels | `Stack` ports that users add, remove, and reorder |
| Threads | Device threads hand data to one graph thread. A node that fails reports its error, and the graph keeps running. |
| Delivery | Values reach the nodes downstream in the order a node sends them. When 1,000 values wait in the queue, a sending thread blocks until the graph catches up, so a stream loses no value unless its output sets `latest=True`. |
| Inspection | Live plots, tables, and previews on each node, and a value inspector on each port and wire |
| Live editing | The graph accepts new nodes and wires while it plays. A new wire delivers the latest value of its output. |
| Reproducibility | Canvases save as JSON `.dag` files with relative paths |
| Sharing | The `Email` password and the `HTTP` authorization field never save to the `.dag` file. A canvas that uses a plugin you lack opens with a placeholder node, which keeps the settings and wires of the original. |

## Installation

LabDAG requires Python 3.11 or later and uses `uv` for dependency management.

```bash
git clone https://github.com/bjamturley/LabDAG.git
cd LabDAG
uv sync
uv run labdag
```

Add `--extra basler`, `--extra mne`, or `--extra mouselite` to `uv sync` to install an optional integration. Pass a `.dag` file to open it at launch:

```bash
uv run labdag experiment.dag
```

## How It Works

A node subclasses `labdag.Node` and declares its ports as class attributes: `In` for an input, `Out` for an output, `Stack` for rows that users add and remove, and `FileInput` for a file picker. Each port carries a `DataType`, which sets the color of its wires and the types it accepts. The built-in types cover numbers, text, Booleans, triggers, colors, arrays, lists, records, tables, signals, images, video, 2D and 3D geometry, and dates.

A `Graph` holds the nodes and the wires between them. One thread owns the graph, and the graph plays or pauses as a unit:

- `play()` calls `start()` on every node. `pause()` calls `stop()`, and each node keeps its values.
- A node's `update()` runs when its inputs receive values, after the nodes upstream of it.
- A device thread hands data to the graph thread with `self.post()`, or assigns an output. `self.background()` runs slow work on a worker thread.
- Wires pass references. Copy a value before you change it in place.

The docstrings in [labdag/graph.py](labdag/graph.py) cover every port option, node method, and scheduling rule.

### Headless Use

The graph runs without the editor. Call `graph.flush()` after `play()` and after each value you push:

```python
from labdag.graph import Graph
from labdag.plugins.default.functions.arrays import Mean
from labdag.plugins.default.objects import List

graph = Graph()
samples = graph.add(List)
mean = graph.add(Mean)
samples.size = 2
graph.connect(samples, "out", mean, "array")
graph.play()
for sample in (10, 20, 30):
    samples.append = sample
    graph.flush()
print(mean.sent["out"])  # 25.0
graph.pause()
```

## Using the Editor

| Action | Control |
| :--- | :--- |
| Add or find a node | Right-click the canvas, use the top menu, or press `Ctrl+F` (`⌘F`) to search |
| Add files | Drag files onto the canvas to create matching nodes |
| Run or pause | Click play in the upper left. A canvas opens paused. |
| Wire | Drag between ports to connect. Drag a wire off its input to reroute or disconnect it. Drop a new wire on the canvas to search the nodes that take it. |
| Inspect a value | Hover a port or a wire to read its type and latest value. Double-click it to open a live preview. |
| Bundle wires | Hold `Z` and drag across wires to add a zip tie |
| Label the canvas | Press `N` to add a note at the pointer. Right-click it to recolor it, and drag its corner to scale it. |
| Edit a node | Double-click or right-click its header to rename or recolor it |

Copy, paste, duplicate (`Ctrl+D`), undo, and redo use the standard shortcuts.

### Chips

Select two or more connected nodes and click `Create Chip` to collapse them into one reusable node. A chip exposes every unwired, unlocked port and every port wired outside the chip. Right-click a port to lock it. Double-click below the chip's header to edit inside, and press `Escape` to return.

`Save Chip` adds the chip to the `Chips` shelf, which keeps its files in your user data folder (`%LOCALAPPDATA%\LabDAG\chips` on Windows). Chips nest.

### Files

A canvas saves as a `.dag` file. This JSON document holds the settings of each node, the wires, and the layout. LabDAG autosaves a canvas that has a file. A `.dag` file stores file paths rather than data, and a path below the file's folder saves relative to that folder, so the folder moves between computers as a unit.

The `Python` and `Console` nodes run what a canvas holds. Read a `.dag` file from another person before you play it.

## Built-In Plugins

The built-in nodes use the same plugin API as custom nodes.

| Menu | Nodes |
| :--- | :--- |
| Values, Objects, Geometry | Hold numbers, text, colors, lists, arrays, records, tables, images, video, signals, shapes, and meshes. `Table` opens CSV, TSV, and SQLite files, and `Record` opens JSON files. |
| Generators, Events | Timers, stopwatches, waveforms, random values, buttons, delays, clocks, and schedulers |
| Functions | Arithmetic, type conversion, routing, statistical tests, and operations on arrays, text, tables, geometry, signals, and images. `Python` runs code that you type. |
| Logic | `IF` and the Boolean gates |
| System, Networking | Camera, microphone, serial port, console, dates and times, TCP, UDP, HTTP, and webhooks |
| Figures | Line, bar, and scatter plots, histograms, and heatmaps |
| Outputs | Speakers, notifications, email, and savers for CSV, SQLite, audio, images, video, and raw values |

## Third-Party Plugins

- `MNE`: Reads, cleans, epochs, and averages EEG and MEG recordings (`--extra mne`). [ERP walkthrough and node reference](docs/mne-plugin.md)
- `MATLAB Function`: Calls a local `.m` function on a trigger. [MATLAB setup and peak example](docs/matlab-plugin.md)
- `Ponemah`: Streams live physiology parameters from DSI Ponemah over TCP.
- `BaslerCamera`: Captures continuous or triggered frames through `pypylon` (`--extra basler`).
- `MouseLite`: Runs live or offline mouse detection, segmentation, pose estimation, and multi-animal tracking (`--extra mouselite`).

## Writing a Custom Plugin

LabDAG discovers node classes in `labdag.plugins` and in installed packages that register the `labdag.plugins` entry point. The name of the entry point sets the plugin's menu. A local editable install works during development.

```toml
[project.entry-points."labdag.plugins"]
sensors = "lab_sensors"
```

Give each node class its own `KIND`, such as `"lab_sensors.scale"`. Saved canvases find the class by this name, so keep it when you rename or move the class. The modules in [labdag/plugins/default](labdag/plugins/default) show each pattern in use.

### Minimal Processing Node

```python
import labdag as ld


class Scale(ld.Node):
    """Multiplies an incoming number by a factor."""

    KIND = "lab_sensors.scale"
    value = ld.In(ld.Number)
    factor = ld.In(ld.Number, 1.0)
    out = ld.Out(ld.Number, like="value")

    def update(self, ports):
        self.out = self.value * self.factor
```

### Hardware or Streaming Node

Open sockets, threads, or device handles in `start()`, close them in `stop()`, and hand incoming data to the graph thread with `self.post()`:

```python
import threading

import labdag as ld


class SensorStream(ld.Node):
    """Reads samples from a device on a thread of its own."""

    KIND = "lab_sensors.stream"
    address = ld.In(ld.Text, "localhost:5000")
    reading = ld.Out(ld.Number)
    ready = ld.Out(ld.Trigger)

    def start(self):
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.read, args=(self.stopped,), daemon=True)
        self.thread.start()

    def read(self, stopped):
        while not stopped.is_set():
            self.post(self.publish, read_device_sample(self.address))

    def publish(self, value):
        self.reading = value
        self.ready = True

    def stop(self):
        self.stopped.set()
        self.thread.join()
```

### Slow Work and Figures

`update()` runs on the graph thread. Hand work that outlasts a frame to `self.background(work, done)`: `work` runs on a worker thread, and `done` takes its result on the graph thread.

Override `figure()` to return a `QWidget` and `draw(figure)` to update it after each `update()`. [Plot example](labdag/plugins/default/_figure.py)

### Testing a Plugin

`tests/test_contract.py` runs on every node that the loader finds, including the nodes of an installed plugin. It checks that each node has a docstring, saves and loads without a change, stops its threads on pause, and hides only ports that exist.

```bash
uv run pytest tests/test_contract.py
```

## Codebase

| Path | Contents |
| :--- | :--- |
| [labdag/graph.py](labdag/graph.py) | The core: `DataType`, the ports, `Node`, and `Graph` |
| `labdag/geometry.py`, `images.py`, `mesh.py`, `signals.py`, `tables.py`, `video.py` | The types, base nodes, and previews of each kind of data |
| [labdag/loader.py](labdag/loader.py) | Plugin discovery |
| [labdag/ui](labdag/ui) | The editor: window, canvas, node items, widgets, and chips |
| [labdag/plugins](labdag/plugins) | The built-in nodes in `default`, and one package per third-party plugin |
| [tests/test_contract.py](tests/test_contract.py) | The rules that every node of every plugin meets |
