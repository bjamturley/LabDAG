<p align="center">
  <img src="labdag/icons/app/node-dog.svg" alt="LabDAG app icon" width="96">
</p>

# LabDAG

[![CI](https://github.com/bjamturley/LabDAG/actions/workflows/ci.yml/badge.svg)](https://github.com/bjamturley/LabDAG/actions/workflows/ci.yml)

LabDAG is a Python dataflow research workbench. Because all functionality lives as simple Python modules, writing plugins for custom hardware and software is a breeze. LabDAG comes with several third-party integrations available.

It also plays very friendly with your AI coding agent of choice for simple iteration. All key functions are exposed for headless development.

## Why LabDAG

Research rigs combine cameras, physiology streams, audio hardware, and custom analysis scripts. LabDAG keeps the entire stack in Python with a friendly UI. A researcher who knows a device protocol can wrap it in one Python file, use NumPy or vendor SDKs directly, and save the experiment canvas as plain JSON.

| Capability | LabDAG |
| :--- | :--- |
| Custom device plugins | Subclass `Node` in one `.py` file with standard Python libraries |
| Data types | Native NumPy arrays, audio clips, images, video buffers, and typed unions |
| Dynamic device channels | First-class `Stack` ports for variable channels, metadata chunks, or columns |
| Thread safety | Single-owner graph with thread-safe `post`, `background`, and output assignment, plus backpressure and fault isolation |
| Inline inspection | Embedded live plots, tables, waveforms, and image previews on the node, and a value inspector on every port and wire |
| Reproducibility | Versioned JSON `.dag` files with relative paths for Git diffs and reusable `chips/*.dag` subgraphs |

## Installation

LabDAG requires Python 3.11 or later and uses `uv` for dependency management.

```bash
uv sync
uv run labdag
```

Install optional integrations as needed:

```bash
uv sync --extra basler
```

Pass a `.dag` file to open it at launch:

```bash
uv run labdag experiment.dag
```

## Core Concepts

### Nodes and Ports

Each node subclasses `labdag.Node` and declares ports as class attributes:

- `In(type, default, choices, beside)` receives values from a wire or inline editor. Pass `None` as the default for a blank number, or set `persist=False` for run-only choices. Set `low` and `high` to bound a number, `slider=True` to edit a bounded number on a slider, `multiline=True` for a text box of several lines, or `masked=True` for a password field.
- `Out(type, like, beside, show_value)` sends values to wired inputs. Set `like="value"` to mirror an input's resolved type, `beside="value"` to share its row, or `show_value=True` to display a value on a wire-only row. Set `latest=True` on a stream so that its newest value replaces one that still waits for the graph.
- `FileInput(suffix, directory=False)` opens a file or folder picker for a `Path` input. Pass a suffix (such as `".csv"`) so users can drop matching files onto the canvas to create that node.
- `Stack(**ports)` defines repeatable port rows that users add, remove, and reorder on the node.

Set `place="header"` on a `Trigger` input to put its button beside the title, `place="bottom"` on an input to put its row below the stacks, or `place="top"` on an output to put its row first.

Override `hidden_ports()` to hide inputs, outputs, or stacks based on current settings. Override `relinked()` to update choices or controls when a user changes a wire.

A node calls these helpers on itself:

| Helper | Use |
| :--- | :--- |
| `self.touch(name=None)` | Ask for another update of the node |
| `self.wired(port)` | Tell whether an input has a link |
| `self.emit(port, value, kind=None)` | Send from an output by name, such as the output of a stack row |
| `self.set_choices(port, choices, value)` | Fill a dropdown at run time |
| `self.report(message)` | Show a message about the node, from any thread |
| `self.post(action, *args)` | Run a method on the graph thread, from any thread |
| `self.background(work, done, latest=False)` | Run slow work on a worker thread of the node, then pass its result to `done` on the graph thread |

`import labdag as ld` gives a plugin every core name: `Node`, `In`, `Out`, `Stack`, `FileInput`, `DataType`, and the built-in types. The modules beside it (`labdag.audio`, `labdag.geometry`, `labdag.images`, `labdag.mesh`, `labdag.preview`, `labdag.stats`, `labdag.tables`, `labdag.video`) hold the types, base nodes, and widgets of each kind of data.

### Data Types

Ports carry a `DataType` that controls wire color, parsing, file loading, and wire compatibility.

| Type | Description |
| :--- | :--- |
| `Any` | Matches every type and checks values at runtime |
| `Number`, `Text`, `Bool`, `Path` | Scalar primitives (`Bool` also accepts `Trigger` pulses, and `Text` also accepts `Number` and `Path`) |
| `Color` | A color as `#rrggbb` text, with a swatch that opens the color dialog |
| `Array`, `List` | NumPy `ndarray` and Python `list` (`List` also accepts `Array`) |
| `TableType` | Named NumPy columns of equal length |
| `Trigger` | Event pulse (accepts multiple incoming wires and `Bool` rising edges) |
| `AudioType` | Mono or multichannel audio clip with sample rate (also accepts `Array`) |
| `ImageType`, `ImageBufferType`, `VideoType` | 2D images, bounded frame sequences, and video playback (`VideoType` feeds its current frame to `ImageType`) |
| `GraphicsType` | Accepts images, videos, or image buffers (including animated GIFs) |
| `PointType`, `ShapeType`, `BoxType`, `EllipseType`, `LineType` | 2D points, closed polygons, axis-aligned boxes or ellipses, and open polylines |
| `Point3DType`, `CubeType`, `SphereType`, `MeshType` | 3D points, axis-aligned cubes, spheres, and indexed triangle meshes |
| `DateType`, `TimeType`, `DatetimeType` | Date, time, and timestamp values with selectable formats |

Key port behaviors:

- Combine types with `|` (such as `ld.Number | ld.Text`).
- Set `wire_type` on custom value classes, or declare `python_types=(dict,)` on an input to accept untyped Python objects.
- Import `Table` and `TableType` from `labdag.tables` for tabular plugins (`table["col"]` returns a NumPy array, `table[i]` returns a row dict, and `table[a:b]` slices rows).
- Unwired audio, image, video, and mesh inputs load local files. A wire overrides the file until you disconnect it.
- A new wire on a value port replays its latest value. Trigger inputs wait for the next pulse or rising edge.
- A custom `DataType` names its own hooks: `casts` maps each type that a wire turns its values into to the function that turns them, `convert` lists the type in the `Convert` node, `editor` builds the widget of an unwired input, and `preview` builds the widget of the value inspector. Register a preview for a built-in type in `labdag.preview.PREVIEWS`.

### Execution Model

A `Graph` runs on one owner thread and plays or pauses as a unit.

1. `play()` calls `start()` on every node and schedules a flush on the owner thread.
2. Topological sorting (`TopologicalSorter`) rejects cycles and updates nodes after their upstream dependencies.
3. A plugin thread (socket, camera SDK, timer) hands work to the owner thread with `self.post()` or assigns an output. `self.background()` runs slow work on a worker thread of the node and returns the result on the owner thread.
4. The queue applies backpressure at `BACKLOG` (1000). `post` drops work once its node stops, supports an `active` callback to drop stale work, and accepts `block=False` for non-blocking callbacks. An output with `latest=True` keeps one waiting value, the newest.
5. The graph isolates plugin exceptions. A failing node reports an error and the graph keeps running. The editor outlines the node in red and names it in the message.
6. `pause()` increments the graph generation, drops stale in-flight events, calls `stop()` on every node, and keeps input values intact.

Four rules shape every `update`:

- Every `update` runs on the owner thread. In the editor, that is the GUI thread. Move work that outlasts a frame to `self.background()`.
- Each value that a node assigns to one output in one update gets a turn of its own. The nodes downstream finish the first value before the second arrives. An `update` that yields continues after the graph handled what it sent, so a loop that assigns and yields streams a sequence one item per turn.
- A node that assigns to one of its own inputs updates again.
- Wires pass references. A node that changes a value in place changes it for every node that holds it. Copy the value first.

In headless scripts, call `graph.flush()` on the owner thread after `play()` and after you push inputs (use `flush(through_current=True)` for live feeds). Use `graph.dump()` and `graph.load(data, classes)` to serialize graphs.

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
| Add a node | Right-click the canvas, use the top menu, or press `Ctrl+F` (`⌘F`) to search |
| Find a node | Press `Ctrl+F` and type its title. The search lists the nodes on the canvas and shows the one you choose. |
| Add files | Drag files onto the canvas to create matching media, data, or `Path` nodes |
| Run or pause | Click play or pause in the upper left (new and reopened canvases start paused) |
| Wire or reroute | Drag between ports to connect. The ports that take the wire stay bright. Drag a wired input to reroute or drop on the canvas to disconnect. Drop a new wire on the canvas to search the nodes that take it. |
| Inspect a value | Hover a port or a wire to read its type and latest value. Double-click it to open a live preview. |
| Read errors | A node whose latest work failed shows a red outline, and the message names it. The clock on the message lists earlier messages. |
| Pan and zoom | Drag the canvas background to pan and scroll to zoom. |
| Multi-select | Hold `Ctrl` and click nodes or drag a selection box |
| Bundle wires | Hold `Z` and drag across wires to add a zip tie. Select the tie and press `Delete` to release. |
| Edit nodes | Double-click or right-click a header to rename or recolor. Right-click a port to lock it on chips. |
| Layout controls | Toggle `Snap to grid`, collapse nodes via `+`/`-`, or flip port sides with the arrows button |
| Standard shortcuts | `Ctrl+C`, `Ctrl+X`, `Ctrl+V`, `Ctrl+D` (duplicate), `Ctrl+A`, `Delete`, `Ctrl+Z`, `Ctrl+Y` or `Ctrl+Shift+Z`, `Ctrl+O`, `Ctrl+S`, `Ctrl+Shift+S` |

Undo and redo cover every edit of the canvas: nodes, wires, values, titles, colors, sizes, positions, stack rows, file selections, locks, chips, and zip ties.

After the first save (`Ctrl+S`), or when you open an existing file, LabDAG autosaves canvas and chip edits. LabDAG asks before it drops a canvas that has no file. `Open Recent` in the file menu lists the latest files.

### Chips

Select two or more connected nodes and click `Create Chip` to collapse them into one reusable node. A chip exposes every unwired, unlocked port and every port wired outside the chip.

- Double-click below a chip header (or click its enter button) to edit inside. Press `Escape` or click the breadcrumb pill to return.
- Click `Save Chip` (or press `Ctrl+S` inside a chip) to save to the `LabDAG/chips` folder in your user data directory. On Windows, this is `%LOCALAPPDATA%\LabDAG\chips`. LabDAG copies the bundled examples when it creates this folder. You can edit or delete your copies.
- Use the `Chips` shelf to insert, rename, recolor, or delete saved chips. Chips support nesting.

## Built-In Plugins

All built-in nodes use the same plugin API as custom nodes.

| Category | Nodes |
| :--- | :--- |
| Values | `Number`, `Text`, `Bool`, `Path`, `Color`, `Note` |
| Objects | `List`, `Array`, `Table`, `Image`, `ImageBuffer`, `Video`, `Audio`, `Bundle` |
| Geometry | `Shape`, `Box`, `Ellipse`, `Line`, `Point`, `Point3D`, `Cube`, `Sphere`, `Mesh` |
| Generators | `Timer`, `Waveform`, `Random` |
| Array Functions | `Length`, `Iterator`, `Get`, `Slice`, `Pop`, `Join`, `Sort`, `Reverse`, `Sum`, `Mean` |
| Core Functions | `Operation`, `Round`, `Counter`, `Type`, `TypeCheck`, `Convert`, `Gate`, `Merge`, `Python` (runs code that you type on its arguments) |
| Stats Functions | `Percentile`, `Percentile Rank`, `Standard Deviation`, `Correlation` (Pearson, Spearman, Kendall), t-tests (one-sample, independent, paired), one-way ANOVA (classical, Welch), Mann-Whitney U, Kruskal-Wallis, Wilcoxon Signed-Rank, Friedman, Shapiro-Wilk, Levene, Two-Sample Kolmogorov-Smirnov, Chi-Square (independence, goodness of fit), Fisher's Exact, Binomial Test |
| Geometry Functions | `Distance`, `Center`, `Contains`, `Intersects`, `Grow`, `Shrink`, `Project` |
| Audio Functions | `Gain`, `Mix`, `Resample`, `FrequencyFilter` |
| Graphics Functions | `Dimensions`, `Resize`, `Rotate`, `Flip`, `Grayscale`, `Invert`, `Mask`, `Overlay` |
| Logic | `IF`, `AND`, `OR`, `XOR`, `NAND`, `NOR`, `XNOR`, `NOT` |
| Events | `Button`, `Delay`, `Clock`, `Scheduler` |
| System | `Camera`, `Console`, `Microphone`, `Serial` (lines to and from a serial port), `Directory`, `Date`, `Time`, `Datetime` |
| Networking | `TCP` (client/server, optional TLS), `UDP`, `HTTP`, `Webhook` |
| Figures | `LinePlot`, `BarPlot`, `ScatterPlot` |
| Table | `Load JSON`, `Load CSV`, `Load SQLite`, `Column` (one column as an array), `Transpose`, `Sort`, `Filter` |
| Outputs | `Speakers`, `Notification`, `Email` (SMTP), `SaveCSV`, `SaveSQLite`, `SaveAudio`, `SaveImage`, `SaveVideo`, `SaveRaw` |

The `Python` and `Console` nodes run what a canvas holds. Read a `.dag` file from another person before you play it.

## Third-Party Plugins

- `MNE`: Reads, cleans, epochs, and averages EEG and MEG recordings with 18 reactive nodes (`--extra mne`). Wires carry recordings, epochs, and evoked responses, and each node shows MNE's plot of its output. [ERP walkthrough and node reference](docs/mne-plugin.md)
- `MATLAB Function`: Calls a local `.m` function on a trigger with argument and return stacks. [MATLAB setup and peak example](docs/matlab-plugin.md)
- `Ponemah`: Streams live physiology parameters from DSI Ponemah over TCP (`localhost:6732` by default) with subject and channel filtering.
- `BaslerCamera`: Captures continuous or triggered frames via `pypylon` (`--extra basler`) with raw NumPy output and selectable metadata chunks.
- `MouseLite`: Runs live or offline mouse detection, segmentation, pose estimation, and multi-animal tracking (`--extra mouselite`).

## Writing a Custom Plugin

LabDAG discovers node classes in `labdag.plugins` and in installed plugins. Give each concrete node class its own `KIND`, such as `"lab_sensors.scale"`. Use your plugin's namespace and keep this name when you rename the class or move it to another module. Set `MENU = "category.subcategory"` on a module or class to choose its menu path.

- A module whose name starts with an underscore stays out of the menu. Keep base classes and helpers there.
- A plugin that fails to import shows in the menu with the reason, and the other plugins load.
- Two plugins that define a `DataType` of one name collide, and the loader refuses the second.
- If two classes declare the same `KIND`, the loader reports both classes and skips the conflicting module.
- Register a plugin through the `labdag.plugins` entry point group in your package's `pyproject.toml`. A local editable install works during development.

```toml
[project.entry-points."labdag.plugins"]
sensors = "lab_sensors"
```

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

Open sockets, threads, or device handles in `start()`, close them in `stop()`, and hand incoming data to the graph thread with `self.post()`. The graph drops posted work once the node stops:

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

### Slow Work

`update` runs on the graph thread. Hand work that outlasts a frame to `self.background()`:

```python
class Fit(ld.Node):
    """Fits a model on a worker thread and sends the result."""

    KIND = "lab_sensors.fit"
    data = ld.In(ld.Array)
    out = ld.Out(ld.Array)

    def update(self, ports):
        data = self.data
        if data is not None:
            self.background(lambda: slow_fit(data), self.finish, latest=True)

    def finish(self, result):
        self.out = result
```

With `latest=True`, a new job replaces the jobs that wait. A failure of the work reports as a failure of the node.

### Inline Figures

Override `figure()` to return a `QWidget` and `draw(figure)` to update it after `update()`. For interactive previews, implement `bind_editor(scene)` on the widget. [Shape editor example](labdag/geometry_editor.py)

## File Format

Saved `.dag` files are UTF-8 JSON documents that store:

- The `version` field must contain the integer `2`. LabDAG reports a format error if the field is missing or has another value.
- Each entry in `nodes` stores the node's `KIND` in the `kind` field, plus stack keys, encoded input values, locked ports, file selections, and canvas layout. An input that a wire feeds stores no value.
- `links`: `[source_index, output_port, target_index, input_port]`.
- `chips`: chip hierarchy and saved chip references.
- `ties`: zip tie positions and wire lane order.

Format 2 uses stable node names. When no plugin declares a saved name, LabDAG shows a placeholder and keeps the node’s settings and all its wires.

`.dag` files store file paths rather than data. Use an output node to write run data to disk. A path below the folder of the `.dag` file saves relative to that folder, so the folder moves between computers as a unit.

## Contributing

CI runs three checks on every push and pull request:

```bash
uv run ruff check
uv run ruff format --check
uv run pytest
```

Run `uvx pre-commit install` once to run the two ruff checks on each commit. `tests/test_contract.py` holds every node of every plugin to the same rules: it has a docstring, it saves and loads again, it leaves no thread after a pause, and `hidden_ports()` names real ports.
