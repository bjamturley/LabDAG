<p align="center">
  <img src="labdag/icons/app/node-dog.svg" alt="LabDAG app icon" width="96">
</p>

# LabDAG

[![CI](https://github.com/bjamturley/LabDAG/actions/workflows/ci.yml/badge.svg)](https://github.com/bjamturley/LabDAG/actions/workflows/ci.yml)

LabDAG is a Python dataflow workbench and editor. Because all functionality lives as simple visual Python modules, writing plugins for custom hardware and software is a breeze. LabDAG comes with several third-party integrations available.

It also plays very friendly with your AI coding agent of choice for simple iteration. All key functions are exposed for headless development.

<p align="center">
  <img src="labdag/media/example.gif" alt="LabDAG example" width="80%">
</p>

## Installation

LabDAG requires Python 3.11 or later and uses `uv` for dependency management.

```bash
git clone https://github.com/bjamturley/LabDAG.git
cd LabDAG
uv sync
uv run labdag
```

Manage optional plugins inside the editor as well. Click `+` beside the component menu to install extra plugins and their dependencies (for example, `uv sync --extra mne`).

Pass a `.dag` file to open it at launch:

```bash
uv run labdag experiment.dag
```

## How It Works

### Ports and types

Declare ports on a subclass of `labdag.Node`. On the class, `In` and `Out` return their descriptors. On a node, an input returns its current value and an output returns the last value it sent. An output starts at `None`. Assign an input to deliver a value or assign an output to send one. Call `node.fire("trigger")` or `graph.fire(node, "trigger")` for a discrete trigger action.

A `Stack` holds ordered rows. Each `Entry` has a stable `key` and a current zero-based `index`. Use `row.changed(ports, "value")`, `row.wired("value")`, and `row.input_type("value")` inside a node. Use `row.port("value")` as the port name in a graph connection.

A `DataType` defines wire color, default value, text parsing, file loading, and serialization. Use `A | B` for inputs that accept either type. A union keeps the first member's default and color and dispatches to member file loaders, codecs, and previews. An `Out(ld.Any, like="value")` forwards the wire type of its input. A plugin can register a type, Python class, implicit wire cast, explicit conversion, port editor, or preview. See the [plugin guide](docs/plugin-guide.md).

## Execution Model

The thread that creates the graph owns topology and runs node callbacks. A GUI connects `wake` to its event loop. A headless script calls `flush()` on the graph thread.

- `play()` applies queued input edits and calls each node's `start()`. Call `flush()` to run the first updates. `pause()` calls `stop()`, cancels queued worker jobs, and retains port values. A node can request an update on resume with `self.touch()` in `start()`.
- The scheduler marks new nodes dirty. While the graph plays, `flush()` calls `update(ports)` in topological order. The set contains input names, stack names for row edits, names of changed row ports, and names passed to `touch(name)`. The initial set can be empty or include populated stacks and pending input changes. The scheduler skips an update while a required input holds `None`. It drops the port names and trigger pulses of each skipped update.
- Input assignment outside a flush queues delivery. Call `flush()` before reading the new value. Inside an update, output assignment propagates to connected inputs. A second emission on the same output waits for downstream nodes to process the first. A trigger input reads `True` during its pulse and resets afterward. A Boolean input on a trigger wire receives both levels.
- A generator update can `yield` between outputs. The scheduler resumes the coroutine after downstream updates and their background jobs. A new input or a stopped node cancels the suspended coroutine.
- Call `self.background(work, done)` on the graph thread to run work on the node's worker thread. The graph calls `done(result)` during a later flush. A device thread can call `self.post(action, *args)` to queue a callback for the graph thread. The graph drops callbacks from an earlier run after a pause. A flush processes available work. Call it again when a worker posts a result.
- Wires pass Python object references. Copy an array or other mutable value before changing data that another node still uses.
- A headless `Graph()` raises node exceptions at the call that runs the work, usually `flush()`. Its `load()` raises when a plugin is absent or a saved file fails to open, and leaves the graph unchanged. The editor passes a `failed` callback to display the failure and continue. Scripts can pass their own callback for the same behavior.

### Headless example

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

The graph, descriptors, registry, and pure data classes work without Qt. The editor and Qt media nodes use the Qt bindings. Import the `Image`, `ImageBuffer`, and `Video` nodes from `labdag.plugins.default.media` and reusable widgets from `labdag.widgets`.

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

Select two or more connected nodes and click `Create Chip` to collapse them into one reusable node. A chip exposes every unwired, unlocked port and every port that connects outside the chip. Right-click a port to lock it. Double-click below the chip's header to edit inside, and press `Escape` to return.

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
| Outputs | Speakers, notifications, email, and savers for tables, audio, images, video, and raw values. `Save Table` appends new rows to a CSV, SQLite, or XLSX file. `Save Video` streams incoming images, or the new frames of an image buffer, until a pause, disconnect, or path change. |

## Third-Party Plugins

- `MNE`: Reads, cleans, epochs, and averages EEG and MEG recordings (`--extra mne`). [ERP walkthrough and node reference](docs/mne-plugin.md)
- `MATLAB Function`: Calls a local `.m` function on a trigger. [MATLAB setup and peak example](docs/matlab-plugin.md)
- `Ponemah`: Streams live physiology parameters from DSI Ponemah over TCP.
- `BaslerCamera`: Captures continuous or triggered frames through `pypylon` (`--extra basler`).
- `MouseLite`: Runs live or offline mouse detection, segmentation, pose estimation, and multi-animal tracking (`--extra mouselite`). The model runs on an NVIDIA or Apple GPU when the machine has one, and on the CPU otherwise. On Windows, `uv sync` installs the torch build for NVIDIA GPUs, and a pip install gets the CPU build.

## Writing a Custom Plugin

LabDAG discovers node classes in `labdag.plugins` and in installed packages that register the `labdag.plugins` entry point. The name of the entry point sets the plugin's menu. A local editable install works during development.

```toml
[project.entry-points."labdag.plugins"]
sensors = "lab_sensors"
```

Give each node class a unique `KIND` in `plugin.name` form, such as `"lab_sensors.scale"`. Saved canvases find the class by this name, so keep it when you rename or move the class. The modules in [labdag/plugins/default](labdag/plugins/default) show each pattern in use.

Use the [plugin guide](docs/plugin-guide.md) for examples of processing, hardware streaming, custom wire types, and interactive figures.

### Testing a Plugin

`tests/test_contract.py` runs on every node that the loader finds, including the nodes of an installed plugin. It checks initialization, mutable state, initial updates, port names, serialization, and thread cleanup.

```bash
uv run pytest tests/test_contract.py
```
