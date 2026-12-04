# LabDAG

LabDAG is a Python dataflow research workbench. Because all functionality lives as simple Python modules, writing plugins for custom hardware and software is a breeze. LabDAG comes with several third-party integrations available.

It also plays very friendly with your AI coding agent of choice for simple iteration. All key functions are exposed for headless development.

## Why LabDAG

Research rigs combine cameras, physiology streams, audio hardware, and custom analysis scripts. LabDAG keeps the entire stack in Python with a friendly UI. A researcher who knows a device protocol can wrap it in one Python file, use NumPy or vendor SDKs directly, and save the experiment canvas as plain JSON.

| Capability | LabDAG |
| :--- | :--- |
| Custom device plugins | Subclass `Node` in one `.py` file with standard Python libraries |
| Data types | Native NumPy arrays, audio clips, images, video buffers, and typed unions |
| Dynamic device channels | First-class `Stack` ports for variable channels, metadata chunks, or columns |
| Thread safety | Single-owner graph with thread-safe `queue`/`emit`, backpressure, and fault isolation |
| Inline inspection | Embedded live plots, tables, waveforms, and image previews on the node |
| Reproducibility | Plain JSON `.dag` files for Git diffs and reusable `chips/*.dag` subgraphs |

## Installation

LabDAG requires Python 3.11 or later and uses `uv` for dependency management.

```bash
uv sync
uv run labdag
```

Install optional extras (`basler` or `mouselite`) as needed:

```bash
uv sync --extra basler
```

## Core Concepts

### Nodes and Ports

Each node subclasses `labdag.Node` and declares ports as class attributes:

- `In(type, default, choices, beside)` receives values from a wire or inline editor. Pass `None` as the default for a blank number, or set `persist=False` for run-only choices.
- `Out(type, like, beside, show_value)` sends values to wired inputs. Set `like="value"` to mirror an input's resolved type, `beside="value"` to share its row, or `show_value=True` to display a value on a wire-only row.
- `FileInput(suffix, directory=False)` opens a file or folder picker for a `Path` input. Pass a suffix (such as `".csv"`) so users can drop matching files onto the canvas to create that node.
- `Stack(**ports)` defines repeatable port rows that users add, remove, and reorder on the node.

Override `hidden_ports()` to hide inputs, outputs, or stacks based on current settings. Override `relinked()` to update choices or controls when a user changes a wire.

### Data Types

Ports carry a `DataType` that controls wire color, parsing, file loading, and wire compatibility.

| Type | Description |
| :--- | :--- |
| `Any` | Matches every type and checks values at runtime |
| `Number`, `Text`, `Bool`, `Path` | Scalar primitives (`Bool` also accepts `Trigger` pulses) |
| `Array`, `List` | NumPy `ndarray` and Python `list` (`List` also accepts `Array`) |
| `TableType` | Named NumPy columns of equal length |
| `Trigger` | Event pulse (accepts multiple incoming wires and `Bool` rising edges) |
| `AudioType` | Mono or multichannel audio clip with sample rate (also accepts `Array`) |
| `ImageType`, `ImageBufferType`, `VideoType` | 2D images, bounded frame sequences, and video playback (`VideoType` feeds its current frame to `ImageType`) |
| `GraphicsType` | Accepts images, videos, or image buffers (including animated GIFs) |
| `PointType`, `ShapeType`, `BoxType`, `EllipseType`, `LineType` | 2D points, closed polygons, axis-aligned boxes or ellipses, and open polylines |
| `DateType`, `TimeType`, `DatetimeType` | Date, time, and timestamp values with selectable formats |

Key port behaviors:

- Combine types with `|` (such as `ld.Number | ld.Text`).
- Set `wire_type` on custom value classes, or declare `python_types=(dict,)` on an input to accept untyped Python objects.
- Import `Table` and `TableType` from `labdag.tables` for tabular plugins (`table["col"]` returns a NumPy array, `table[i]` returns a row dict, and `table[a:b]` slices rows).
- Unwired audio, image, and video inputs load local files. A wire overrides the file until you disconnect it.
- A new wire on a value port replays its latest value. Trigger inputs wait for the next pulse or rising edge.

### Execution Model

A `Graph` runs on one owner thread and plays or pauses as a unit.

1. `play()` calls `start()` on every node and schedules a flush on the owner thread.
2. Topological sorting (`TopologicalSorter`) rejects cycles and updates nodes after their upstream dependencies.
3. Background threads (sockets, camera SDKs, timers) push work through `graph.queue()`, `graph.send()`, or `graph.emit()`.
4. `graph.queue()` applies backpressure at `BACKLOG` (1000), supports an `active` callback to drop stale work, and accepts `block=False` for non-blocking callbacks.
5. `graph.call()` isolates plugin exceptions so a failing node reports an error without stopping the graph.
6. `pause()` increments the graph generation, drops stale in-flight events, calls `stop()` on every node, and keeps input values intact.

In headless scripts, call `graph.flush()` on the owner thread after `play()` and after you push inputs (use `flush(through_current=True)` for live feeds). Use `graph.dump()` and `graph.load(data, classes)` to serialize graphs.

```python
from labdag.graph import Graph
from plugins.default.functions.arrays import Mean
from plugins.default.objects import List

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
| Add files | Drag files onto the canvas to create matching media, data, or `Path` nodes |
| Run or pause | Click play or pause in the upper left (new and reopened canvases start paused) |
| Wire or reroute | Drag between ports to connect. Drag a wired input to reroute or drop on the canvas to disconnect. |
| Pan and zoom | Drag the canvas background to pan and scroll to zoom |
| Multi-select | Hold `Ctrl` and click nodes or drag a selection box |
| Bundle wires | Hold `Z` and drag across wires to add a zip tie. Select the tie and press `Delete` to release. |
| Edit nodes | Double-click or right-click a header to rename or recolor. Right-click a port to lock it on chips. |
| Layout controls | Toggle `Snap to grid`, collapse nodes via `+`/`-`, or flip port sides with the arrows button |
| Standard shortcuts | `Ctrl+C`, `Ctrl+V`, `Delete`, `Ctrl+Z`, `Ctrl+O`, `Ctrl+S`, `Ctrl+Shift+S` |

After the first save (`Ctrl+S`), or when you open an existing file, LabDAG autosaves canvas and chip edits.

### Chips

Select two or more connected nodes and click `Create Chip` to collapse them into one reusable node. A chip exposes every unwired, unlocked port and every port wired outside the chip.

- Double-click below a chip header (or click its enter button) to edit inside. Press `Escape` or click the breadcrumb pill to return.
- Click `Save Chip` (or press `Ctrl+S` inside a chip) to save to `chips/<name>.dag`.
- Use the `Chips` shelf to insert, rename, recolor, or delete saved chips. Chips support nesting.

## Built-In Plugins

All built-in nodes use the same plugin API as custom nodes.

| Category | Nodes |
| :--- | :--- |
| Values | `Number`, `Text`, `Bool`, `Path` |
| Objects | `List`, `Array`, `Image`, `ImageBuffer`, `Video`, `Audio`, `Bundle` |
| Geometry | `Shape`, `Box`, `Ellipse`, `Line`, `Point` |
| Generators | `Timer`, `Waveform`, `Random` |
| Array Functions | `Length`, `Iterator`, `Get`, `Slice`, `Pop`, `Join`, `Sort`, `Reverse`, `Sum`, `Mean` |
| Core Functions | `Operation`, `Round`, `Counter`, `Type`, `TypeCheck`, `Convert`, `Gate`, `Merge` |
| Stats Functions | `Percentile`, `Percentile Rank`, `Standard Deviation`, `Correlation` (Pearson, Spearman, Kendall), t-tests (one-sample, independent, paired), one-way ANOVA (classical, Welch), Mann-Whitney U, Kruskal-Wallis, Wilcoxon Signed-Rank, Friedman, Shapiro-Wilk, Levene, Two-Sample Kolmogorov-Smirnov, Chi-Square (independence, goodness of fit), Fisher's Exact, Binomial Test |
| Geometry Functions | `Distance`, `Center`, `Contains`, `Intersects`, `Grow`, `Shrink` |
| Audio Functions | `Gain`, `Mix`, `Resample`, `FrequencyFilter` |
| Graphics Functions | `Dimensions`, `Resize`, `Rotate`, `Flip`, `Grayscale`, `Invert`, `Mask`, `Overlay` |
| Logic | `IF`, `AND`, `OR`, `XOR`, `NAND`, `NOR`, `XNOR`, `NOT` |
| Events | `Button`, `Delay`, `Clock`, `Scheduler` |
| System | `Camera`, `Microphone`, `Directory`, `Date`, `Time`, `Datetime` |
| Networking | `TCP` (client/server, optional TLS), `UDP`, `HTTP`, `Webhook` |
| Figures and Tables | `LinePlot`, `BarPlot`, `ScatterPlot`, `Table`, `Load JSON`, `Load CSV`, `Load SQLite`, `Transpose`, `Sort`, `Filter` |
| Outputs | `Speakers`, `Notification`, `Email` (SMTP), `SaveCSV`, `SaveSQLite`, `SaveAudio`, `SaveImage`, `SaveVideo`, `SaveRaw` |

Notable defaults and conventions:

- `List` and `Array` accept a `size` cap and `append` input for rolling buffers.
- Geometry nodes accept an optional `reference` image, video, or image buffer for interactive tracing in pixel coordinates.
- Statistical tests output `statistic` and `p_value` and accept 1D numeric lists or arrays (count-matrix tests also accept `Table`).
- Wire measurements through `Bundle` into `SaveCSV` or `SaveSQLite` to log one synchronized row per trigger.
- Plot nodes expose an `image` output for `SaveImage` in both editor and headless runs.

## Third-Party Plugins

- `MATLAB Function`: Calls a local `.m` function on a trigger with argument and return stacks. [MATLAB setup and peak example](docs/matlab-plugin.md)
- `Ponemah`: Streams live physiology parameters from DSI Ponemah over TCP (`localhost:6732` by default) with subject and channel filtering.
- `BaslerCamera`: Captures continuous or triggered frames via `pypylon` (`--extra basler`) with raw NumPy output and selectable metadata chunks.
- `MouseLite`: Runs live or offline mouse detection, segmentation, pose estimation, and multi-animal tracking (`--extra mouselite`).

## Writing a Custom Plugin

Drop a Python module or package into the `plugins` folder. The loader discovers every `Node` subclass on startup. Set `MENU = "category.subcategory"` on a module or node class to choose its menu path (dotted paths such as `"lab.sensors.pressure"` create nested menus).

### Minimal Processing Node

```python
import labdag as ld


class Scale(ld.Node):
    """Multiplies an incoming number by a factor."""

    value = ld.In(ld.Number)
    factor = ld.In(ld.Number, 1.0)
    out = ld.Out(ld.Number, like="value")

    def update(self, ports):
        self.out = self.value * self.factor
```

### Hardware or Streaming Node

Open sockets, threads, or device handles in `start()`, close them in `stop()`, and push incoming data through `self.graph.queue()` with an `active` guard:

```python
import threading
from functools import partial

import labdag as ld


class SensorStream(ld.Node):
    """Reads lines from a background device thread."""

    address = ld.In(ld.Text, "localhost:5000")
    reading = ld.Out(ld.Number)
    ready = ld.Out(ld.Trigger)

    stopped = None

    def start(self):
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, args=(self.stopped,), daemon=True)
        self.thread.start()

    def run(self, stopped):
        def current():
            return self.stopped is stopped and not stopped.is_set()

        while current():
            value = read_device_sample(self.address)
            self.graph.queue(partial(self.publish, value), self, active=current)

    def publish(self, value):
        self.reading = value
        self.ready = True

    def stop(self):
        if self.stopped is not None:
            self.stopped.set()
            self.thread.join()
            self.stopped = None
```

### Inline Figures

Override `figure()` to return a `QWidget` and `draw(figure)` to update it after `update()`. For interactive previews, implement `bind_editor(scene)` on the widget. [Shape editor example](labdag/geometry_editor.py)

## File Format

Saved `.dag` files are UTF-8 JSON documents that store:

- `nodes`: class path (`module.ClassName`), stack keys, encoded input values, locked ports, file selections, and canvas layout.
- `links`: `[source_index, output_port, target_index, input_port]`.
- `chips`: chip hierarchy and saved chip references.
- `ties`: zip tie positions and wire lane order.

`.dag` files store file paths rather than data. Use an output node to write run data to disk.
