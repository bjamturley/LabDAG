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

LabDAG uses `uv` for dependency management.
The project requires Python 3.11 or later.

```bash
uv sync
```

Install optional hardware extras as needed, such as the Basler camera SDK:

```bash
uv sync --extra basler
```

For mouse tracking, install the `mouselite` extra. See [Live mouse tracking](#live-mouse-tracking) for CPU, GPU, and combined Basler setup.

Launch the editor from the project root:

```bash
uv run labdag
```

## Core Concepts

### Nodes and Ports

Every node subclasses `labdag.Node` and declares its ports as class attributes:

- `In(type, default, choices, beside)` receives values from a wire or an inline editor.
- `Out(type, like, beside, show_value)` sends values to every linked input. Set `like="value"` to share one field between the input and output handles. For a wire-only input, set `show_value=True` to display the result in that field.
- `FileInput()` opens a file picker for a `Path` input. Use `FileInput(directory=True)` to choose a folder. Give it a suffix such as `FileInput(".csv")` to create that node when someone drops a matching file on the canvas.
- `Stack(**ports)` defines a repeatable group of ports that users add, remove, and reorder on the node.

Use `In(ld.Number, None)` for a number that starts blank. Omitting the default uses the type's default value. Set `persist=False` on an input for a choice that applies only to the current run. Set `minimum=2` on a stack to require at least two rows.

Override `hidden_ports()` to show controls that depend on other inputs. Return the names of the inputs or outputs to hide. For example, Iterator hides `trigger` while `step` is off. For a stack entry, use its full port name, such as `items.0.value`. The editor checks visibility on nodes and chips, even while the graph pauses. The graph keeps the values and wires of hidden ports. A plugin can use its mode to decide which inputs to act on.

Return a stack name such as `vertices` to hide the entire stack. Use `relinked()` to update choices or controls as soon as the user changes a wire. An output with `beside="value"` shares the input row and keeps its own type. An input with `beside="value"` adds a manual control to that row.

### Data Types

Ports carry a `DataType` that controls wire color, parsing, file loading, and link compatibility.

| Type | Description |
| :--- | :--- |
| `Any` | Accepts and matches every type |
| `Number` | Floating-point number |
| `Text` | String value |
| `Bool` | Boolean value (also accepts `Trigger` pulses) |
| `Path` | File or folder path string |
| `Array` | NumPy `ndarray` |
| `List` | Python list (also accepts `Array`) |
| `TableType` | Named NumPy columns of equal length |
| `Trigger` | Event signal (accepts multiple incoming links) |
| `AudioType` | Mono or multichannel audio clip with sample rate (also accepts `Array`) |
| `ImageType` | 2D image with inline preview. A Video output supplies its current frame. |
| `ImageBufferType` | Bounded sequence of images with a target frame rate |
| `VideoType` | Video file or image buffer with playback position |
| `GraphicsType` | Accepts an image, video, or image buffer. Its file picker opens still images and videos, including animated GIFs |
| `PointType` | Point with finite numeric x and y coordinates. A Point also serves as a shape. |
| `ShapeType`, `BoxType`, `EllipseType`, `LineType` | Closed polygon, axis-aligned box or ellipse, and open polyline |
| `DateType`, `TimeType`, `DatetimeType` | Date, time, and combined timestamps with selectable display formats |

Types support unions with `|` (for example, `ld.Number | ld.Text | ld.Any`). An `Out(ld.Any, like="value")` port forwards the resolved type of the `value` input.

An `Any` output can also carry different types over the same wire. The graph checks each value against the receiving input, reports a mismatch, and delivers the next compatible value. For a custom value class, set its `wire_type` to its `DataType`. An input can also accept a Python class that has no wire type. For example, Iterator uses `python_types=(dict,)` on its `items` input to accept JSON objects and table rows.

A custom `DataType` can expose one field to a compatible input. For example, `VideoType` declares `component=(ImageType, "image")` so an Image input receives the current frame directly.

For a custom data loader, import `Table` and `TableType` from `labdag.tables`, declare `out = ld.Out(TableType)`, and send a value such as `self.out = Table({"latency_s": samples})`. Use `table["latency_s"]` for a NumPy column, `table[3]` for a row as a dict, and `table[10:20]` for a Table slice. Pass `table.columns` to any function that accepts a dict of arrays.

Unwired audio, image, and video inputs can load a file. Connect a wire to use live data and disconnect it to restore the selected file. A `Trigger` input fires on each trigger pulse or when a Boolean source changes from false to true.

Connecting a value output replays its latest value to a compatible value input. Trigger inputs wait for the next pulse or rising edge. When several branches send pulses to the same Trigger input, each pulse gets its own update. A Bool input starts false when it connects to a Trigger output. Each pulse sets connected Bool inputs to true for one downstream update, then resets them together.

### Execution Model

A `Graph` runs on one owner thread and plays or pauses as a unit.

1. Calling `play()` runs `start()` on every node and requests a flush. The editor runs the pending updates on the owner thread.
2. Topological ranking (`TopologicalSorter`) rejects cycles and updates each node after its upstream dependencies.
3. Background threads (sockets, camera SDKs, timers) push work with `graph.queue()`, `graph.send()`, or `graph.emit()`.
4. `graph.queue()` applies backpressure once queued items reach `BACKLOG` (1000) and supports an `active` callback to cancel stale stream work. Pass `next_flush=True` to resume work on the next call to `flush()`.
5. `graph.call()` isolates plugin exceptions so a failing node reports an error without crashing the graph.
6. Calling `pause()` increments the graph generation, drops stale in-flight events, and calls `stop()` on every node while keeping current input values.

You can edit inputs while the graph pauses. If you click a Trigger input several times while paused, the node receives each pulse when the graph resumes.

In a headless script, call `graph.flush()` on the owner thread after `play()` and after sending new values. Use `graph.dump()` to serialize nodes and links and `graph.load(data, classes)` to load them.

For a live feed, use `graph.flush(through_current=True)` to process the work already in the queue. A device callback that must return promptly can use `graph.queue(action, node, block=False)`. It returns `False` when the backlog is full.

This headless graph reports the mean of the last two samples.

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

The canvas displays live values, pulsing wires, and inline figures.

| Action | Control |
| :--- | :--- |
| Add a node | Right-click the canvas background or use the top component menu |
| Search for a node to add | Press `Ctrl+F` (`⌘F` on macOS) and type a node name or category. Use the arrow keys and `Enter`, or click a match, to add it at the center of the canvas. |
| Add files | Drag files from the desktop onto the canvas. Release to place the previewed nodes. Images, videos, audio, CSV, JSON, and SQLite files use their matching nodes. Other files use Path. |
| Run or pause the canvas | Click the play or pause button in the upper left |
| Connect two nodes | Drag between an output and a compatible input. Hover over a handle to see its wire type or a node title to read its description. |
| Pan and zoom | Drag the background to pan, scroll the wheel to zoom |
| Multi-select | Hold `Ctrl` and click nodes or drag a selection box |
| Rename or recolor a node | Double-click or right-click the node header |
| Lock a port | Right-click a port handle to hide an unwired port on chips |
| Bundle wires with a zip tie | Hold `Z` (or click the zip tie button) and drag across two or more wires |
| Move or remove a zip tie | Drag the tie to move the bundled wires. Select the tie and press `Delete` to release them. |
| Copy, paste, delete, undo | `Ctrl+C`, `Ctrl+V`, `Delete`, `Ctrl+Z` |
| Open, save, save as | `Ctrl+O`, `Ctrl+S`, `Ctrl+Shift+S` |
| Start a blank canvas | Click `New canvas`. New and reopened canvases start paused |
| Reroute or disconnect a wire | Drag a wired input to another input or drop it on the background |
| Inspect an array or list | Click the displayed value to see its items |
| Fire a trigger | Click the button beside its input |
| Set a date or time | Type in the field or click its calendar or clock button. A Datetime picker lets you set both. |
| Edit a Shape or Line | Click the preview to append a vertex or click a segment to insert one. Drag a vertex to move it. Right-click to remove it. |
| Edit a Point, Box, or Ellipse | Click to place a Point. Drag between opposite corners to draw a Box or Ellipse. Drag the point or either corner to move it. |
| Snap nodes to the grid | Toggle `Snap to grid` |
| Collapse or expand a node | Click the minus or plus button in its header |
| Flip input and output sides | Click the opposing arrows beside the collapse button. Click again to flip back. |

Press `Ctrl+S` to choose a file for a new graph. After the first save, or when you open an existing graph, edits save automatically to that file, including edits inside chips on the canvas. If you leave a new graph before its first save, LabDAG discards it without a prompt.

### Chips

Select two or more connected nodes and click `Create Chip` to collapse them into one node. A chip exposes every unwired, unlocked port and every port linked outside the chip.

- Double-click below a chip header (or click its enter button) to edit the inside of the chip.
- Click the top breadcrumb pill or press `Escape` to return to the top level.
- Click `Save Chip` to store a chip in `chips/<name>.dag`. Save the chip again to use its edited contents in future copies.
- Use the `Chips` shelf to insert, rename, recolor, or delete a saved chip. Chips can contain other chips. Inside a chip, `Ctrl+S` saves the current chip.

## Built-In Plugins

All default nodes are plugins...

- `values`: `Number`, `Text`, `Bool`, `Path`
- `objects`: `List`, `Array`, `Image`, `ImageBuffer`, `Video`, `Audio`, `Bundle`.
  - Wire a complete List or Array to `value` to inspect it and pass it through. To build a collection, send individual values to `append` and use `clear` to empty it. Disconnect `value` to return to the local collection.
  - Set `size` to keep the last N list items or array rows in order. The cap applies to both `value` and `append`. Leave `size` blank for no cap, or set it to zero for an empty collection.
  - To read one list item or array row, connect `out` to `Get` under Functions → Arrays. Set `index` to `0` for the first item or `-1` for the last.
  - Wire a nonnegative whole number to `size` to change the limit during a run. A smaller limit discards older local items. With a whole collection on `value`, it limits the output and keeps the source intact. With no cap, Array preserves the source array’s shape and element type. List converts a two-dimensional array to a list of rows.
  - `ImageBuffer` emits a snapshot on every frame, starting with the first. Set `capacity` in frames and `fps` for playback or export. Both default to 30. Fire `clear` to empty the buffer.
  - `Audio` keeps the sample rate and channels from a file or clip. For a sample array, set `sample_rate` to its capture rate. The preview shows the first channel against time in seconds.
- `Geometry` contains Shape, Box, Ellipse, Line, and Point. Each node passes geometry from its `value` input to its output. Shape accepts any geometry primitive. Disconnect `value` to use the node’s local inputs.
  - Wire a List of Points or numeric `[x, y]` pairs to the `value` input of Shape or Line. Both connect successive vertices in list order. Line stops at the last vertex. Shape closes the final edge and accepts one list per contour for holes or disconnected parts. The `points` output preserves vertex order. To define vertices locally, type `x, y` in each row or wire a Point.
  - Every geometry node accepts an Image or Video on its optional `reference` input. Trace over the image or current video frame in source pixels, with the origin at the upper left. The editor also works on a blank grid and while the graph pauses. Wire `value` for a read-only preview.
  - Box and Ellipse expose `top corner` and `bottom corner` as Points. Point exposes `x` and `y` as separate Numbers. A wire controls its corner or coordinate while you edit the other one. For example, wire Mouse Lite’s `center` to Point’s `value` to read and plot the mouse’s x and y coordinates.
  - An Image Buffer can also supply the reference. The preview shows its latest frame.
  - With a wire on `value`, the local controls fold away. The component outputs stay available. For example, wire `Box.top_corner_out` to `Point.value`, then read the corner coordinates from `x_out` and `y_out`. Disconnect the box’s `value` wire to use its local corners again.
- `generators`: `Timer`, `Waveform`, `Random`
  - `Timer` counts up or down from `time` by `every`. A countdown stops at zero and `reset` restores the start value. `Random` draws a number between `low` and `high` for each trigger.
  - `Waveform` produces a sine, triangle, square, or sawtooth array. Set frequency in hertz, phase in degrees, duration in seconds, and resolution in samples per second.
- `functions`: `Length`, `Iterator`, `Get`, `Slice`, `Pop`, `Join`, `Sort`, `Reverse`, `Sum`, `Mean`
  - Every node under `Functions → Arrays` accepts List and Array wires. `Length` counts top-level list items or all array elements. `Sort` needs comparable items. `Sum` and `Mean` accept numeric lists, including rectangular nested lists.
  - `Slice`, `Sort`, `Reverse`, and the remainder from `Pop` keep the input collection type. `Join` returns a list when any input is a list. For array inputs, it uses NumPy's concatenation rules.
  - `Length`, `Get`, `Slice`, and `Iterator` also accept a Table. Length counts rows, Get returns a row as a dict, and Slice returns a Table with the same columns.
  - Iterator sends one list item, array row, or table row at a time. A new collection starts at its first item. Turn off `enabled` to pause, turn on `loop` to repeat, or turn on `step` to advance with the trigger. Automatic loops yield to the graph between passes.
  - To visit every cell, wire the table to an Iterator and its `out` to a second Iterator’s `items`. The first runs `for row in table`. The second sends each column name on `key` and its cell on `value`, in column order. Automatic iteration finishes each row before the next. With both nodes in step mode, trigger the first to choose the next row and the second to read the next cell. The same key and value outputs work for JSON objects.
  - These array nodes appear under `functions.arrays`. The `functions` menu also includes `Operation`, `Round`, `Counter`, `Type`, `TypeCheck`, `Convert`, `Gate`, and `Merge`.
  - Under `Functions → Stats`, Percentile finds the value at a percentage from 0 to 100. It defaults to 50 (the median). Percentile Rank finds the percentage rank of a score and averages ties. Standard Deviation defaults to sample SD and also offers population SD. All three use every element of a numeric List or Array.
  - Correlation offers Pearson, Spearman, and Kendall. Each test sends a `statistic` and a `p_value`. For correlation, the statistic is the coefficient. Wire a one-dimensional List or Array of finite numbers to each sample input. For paired tests, keep observations in the same order. An invalid sample clears both outputs and reports an error.
  - Choose a one-sample, independent, or paired t-test to compare means. The independent test defaults to Welch and also offers Student. For several groups, One-Way Analysis of Variance (ANOVA) offers classical and Welch methods. Add one stack row per group. Mann-Whitney U and Kruskal-Wallis compare independent groups by rank. Wilcoxon Signed-Rank and Friedman compare paired or repeated measurements by rank.
  - Shapiro-Wilk tests normality, Levene compares variances, and Two-Sample Kolmogorov-Smirnov compares distributions. Chi-Square Independence and Fisher's Exact Test accept a count matrix as a Table, List, or Array. Chi-Square Goodness of Fit compares observed counts with expected counts. Binomial Test compares successes in a fixed number of trials with a specified probability.
  - `Operation` starts with two input rows. Enter or connect a value in each row. For `mod`, 23 in the first row and 10 in the second gives 3. Use `+` to add more operands. The node applies the operation from left to right.
  - A blank operand makes `Operation` wait. It supports arithmetic, powers, minimum, and maximum on numbers and arrays. Select `+` to join text. `Round` rounds a number or each array element to the chosen number of decimal places.
  - `Convert` updates its target menu for the connected type and the current value. Convert an Image to Array for 8-bit RGBA pixels, or convert a grayscale, RGB, or RGBA array to Image. Audio to Array gives the sample data. Image Buffer to List gives the frames in arrival order.
  - `Gate` sends each row’s current value when it opens, then forwards changes on that row. `Merge` sends each changed row through one output. Simultaneous changes arrive downstream one at a time in row order.
  - `Type` returns the type of each input as Text, such as `Path` or `Number`. For values without a LabDAG type, it returns the Python class name. `TypeCheck` returns true when all inputs in use carry the same type.
  - In `Functions → Convert`, choose `List` to get a shape’s points in boundary order. A box gives four corners and an ellipse gives a sampled outline. Choose `Shape` to close a list of Points or numeric `[x, y]` pairs in order. Shapes with holes or disconnected parts use one nested list per contour.
  - `Counter` passes each input through the output on the `value` row with its original type. The separate `out` port sends the count, which starts at zero and increases by `interval` (default 1) for each input, including repeats. Fire `reset` to set the count to zero. A value that arrives with a reset still passes through.
  - Under `Functions → Geometry`, Distance returns the straight-line distance between two points. Center returns the centroid of a filled shape, the point halfway along a Line’s length, or the Point itself. A zero-area polygon uses the center of its bounds. Contains tests the entire inner shape. Intersects returns true if the shapes share even one point, including edge or corner contact.
  - Grow and Shrink move the boundary outward or inward by a nonnegative distance in coordinate units. Grow by 5 adds a 5-pixel margin in image coordinates. Corners and line ends round off. Shrink can split a narrow shape or return an empty shape. A distance of zero returns the input. Polygonal offsets approximate curved edges with straight segments.
- `logic`: `IF`, `AND`, `OR`, `XOR`, `NAND`, `NOR`, `XNOR`, `NOT`
- `events`: `Button`, `Delay`, `Clock`, `Scheduler`
  - `Clock` sends a trigger at each interval while enabled. `Delay` schedules a separate pulse for each trigger it receives. A graph pause cancels its pending pulses. Timer, Clock, and Delay accept milliseconds, seconds, or minutes.
  - Enter or wire one future Datetime per Scheduler row. Each row fires once in chronological order, even when two rows share a time. At each signal, `previous` shows the time that just fired and `next` shows the earliest pending time. The scheduler empties each row when it fires and skips expired times on play. Fire `clear` to empty all rows and both Datetime fields.
- `system`: `Camera`, `Date`, `Datetime`, `Directory`, `Microphone`, `Time`
  - Choose a folder in `Directory` or wire a Path to it. Its `out` port sends a sorted list of absolute paths to files in the folder and its subfolders. Fire `refresh` to scan it again.
  - `Camera` sends images from the default camera. `Microphone` sends mono sample arrays from the default input. Its defaults are 1,024 samples per block at 48,000 Hz. To record at another rate, set the same rate on Microphone and on the Audio or SaveAudio node that receives its arrays.
  - If the graph queue fills, Microphone drops the incoming block and reports how many samples it lost. The message also identifies sample loss at the input device if it overflows.
  - `Date`, `Time`, and `Datetime` offer selectable display formats and capture the current date or time on a trigger.
- `Networking` contains TCP, UDP, HTTP, and Webhook. Each node sends the incoming text or response on `out` before it fires `received`.
  - Enable TCP and choose **Client** to connect to a device or **Listen** to accept one client at a time. Set `host` and `port`. In Client mode, turn on `tls` for a server with a trusted certificate. Once `connected` turns true, enter a command in `payload` and fire `send`. Text mode adds a newline to each command and reads UTF-8 lines up to 64 KiB. Hex mode sends exact bytes and returns each stream chunk as hex.
  - Enable UDP and set the destination `host` and `port`. Each `send` sends one text or hex datagram. To receive on a known port, set `local_port`. Zero lets the OS choose a port and `bound_port` shows its choice. Each incoming datagram supplies `sender_host` and `sender_port`.
  - For HTTP, choose GET, POST, PUT, PATCH, DELETE, HEAD, or OPTIONS. Set the URL, add any headers and body, and fire `send`. Read the status, response headers, and response text, including HTTP error responses. The node returns redirects to the graph. Use the masked `authorization` field for credentials such as a Bearer token. Reenter it when you reopen the graph.
  - Enable Webhook to accept HTTP POST requests. By default it listens at `http://127.0.0.1:8080/webhook`. Each matching request supplies its target, headers, and body and gets a 200 response with the text in `reply`. Set `host` to a local interface address to accept requests from other machines. HTTP responses and webhook request bodies each have an 8 MiB limit.
- `Functions → Audio` includes `Gain`, `Mix`, `Resample`, and `FrequencyFilter`.
  - `Gain` uses decibels. `Mix` adds tracks with a gain per row, pads shorter tracks with silence, and sends mono tracks to each output channel. Use `Resample` to bring clips to the same rate before mixing. `FrequencyFilter` applies a low-pass or high-pass cutoff in hertz to each channel.
- `Functions → Graphics` includes `Dimensions`, `Resize`, `Rotate`, `Flip`, `Grayscale`, `Invert`, `Mask`, and `Overlay`. Select an image or video file, or connect an Image, Video, or Image Buffer to `value`. An Image produces an Image. A Video or Image Buffer produces a Video with the frame’s playback position.
  - Dimensions passes the current frame through and sends its pixel dimensions to the `width` and `height` Number outputs.
  - Set `loop` on the node that plays the file or buffer. Downstream transforms follow its frames. Changing a transform setting reapplies it to the current source frame.
  - Resize sets the exact width and height in pixels. Rotate turns frames clockwise and expands them to fit. Flip accepts Horizontal, Vertical, or Both. Grayscale and Invert preserve alpha.
  - Mask makes pixels outside the shape transparent. Turn on `invert` to make pixels inside transparent instead. Shape coordinates use pixels in the input frame.
  - Overlay draws a colored outline for each shape. Add a row for each shape and enter or wire an optional label. Drag rows to change the draw order. Each row keeps its color.
- `figures`: `LinePlot`, `BarPlot`, `ScatterPlot`, `Table`
  - Connect one array to `y`. Use the plus button to add X axes and give each axis a label, such as “Seconds” or “Sample”. On line and scatter plots, the first X axis sets sample positions when it contains one number per sample. Bars use sample order by default. Each additional axis labels the same samples. Leave an axis unwired to show sample numbers, or drag it to change its order.
  - With two or more X axes, turn on `share_scale` when the numeric axes use the same units. The plot uses their combined range and places equal X values at the same horizontal position. Text labels stay with their samples.
  - Connect a plot’s `image` output to `SaveImage` to save the figure with all its axes. Resize the preview to set the image dimensions. The `clear` trigger clears both the preview and the output until the next X or Y input arrives.
  - The `image` output also works in a headless graph before you open a preview.
  - `Table` previews a Table or a list of records on `value` and sends a Table on `out`. With `value` disconnected, each column event adds one row to the local log and sends the updated Table. Give each column a label or use its wire type as the heading. Drag a column’s stack row to reorder it with its history. Fire `clear` to empty the log.
- Under `Table`, choose `Load JSON`, `Load CSV`, or `Load SQLite`. Select a file or wire a Path. Fire `reload` to read the same file again.
  - Load CSV previews a UTF-8 CSV or TSV file and sends one Table on `out`. The header names the columns. Numeric columns use numbers, blank numeric cells use NaN, and padded identifiers such as `007` stay text. Repeated headings receive distinct names.
  - Load SQLite lists the file’s tables and views in a dropdown. Choose one to preview it and send it on `out`. Reload replaces the table in either loader.
  - `Transpose` swaps rows and columns. Each input row becomes a column named `Row 1`, `Row 2`, and so on. Output rows follow the order of the input headings. Only cell values appear in the output.
  - `Sort` and `Filter` offer three scopes. In `Table` scope, choose a key column. Sort moves whole rows together. Filter keeps only rows that pass its comparison. For example, select `latency`, choose `≤`, and enter `0.5` to keep trials at or below half a second.
  - In `Row` scope, enter the row number from the preview (the first row is 1). In `Column` scope, choose a heading. Sort rearranges cells within that row or column. Filter clears nonmatching cells in place. Sort keeps ties in their original order and puts missing values last in either direction. Filter treats missing values as nonmatches.
  - Load JSON sends the decoded value to `out`. If the file contains a list of records, connect `out` to `Table.value` to preview the rows.
- `outputs`: `Speakers`, `Notification`, `Email`, `SaveCSV`, `SaveAudio`, `SaveImage`, `SaveVideo`, `SaveRaw`, `SaveSQLite`
  - `SaveAudio` records WAV, FLAC, or OGG. `SaveImage` writes PNG, JPEG, or BMP. `SaveVideo` records live images to MP4 or saves an image buffer on a trigger. `SaveRaw` appends a pickle record for each value.
  - For live frames, set `SaveVideo.fps` to the source frame rate. A pause, disconnect, or path change finishes the recording. For a buffer, fire `save` to write the frames it holds at the buffer’s own rate.
  - To record one CSV row per event, wire each measurement to a `Bundle` row, connect each row’s output to a `Save CSV` column, and wire the event to `Bundle.trigger`. Save CSV appends to an existing file in its original column order. Choose a new file if you change the column labels or count.
  - Save SQLite uses the same column inputs and appends one row per update. Use distinct labels or let each column take its wire type as its name. The first row creates the database and table if needed. Lists, arrays, and JSON objects occupy one cell each as JSON text.
  - `SaveImage` replaces the image at its path on each frame. `SaveAudio` records successive blocks until a pause or path change. Keep the format, sample rate, and channel count constant within a recording.
  - Add a row in `Speakers` for each output device. It plays clips at their own rate and treats plain sample arrays as 48,000 Hz. `Notification` displays each incoming text or number as a system notification.
  - For `Email`, enter one recipient address in `to`, set `subject` and `body`, and fire `send`. Each trigger takes a copy of the message. A pause cancels messages that still wait to send. A delivery in progress can finish.
  - Enter the SMTP server in `host` and the sender address in `sender`. The `port` input defaults to 587 for STARTTLS. Use port 465 for implicit TLS. If the server requires login, fill in `username` and `password`. The node masks the password field and clears it when you reopen the graph. All five settings accept wires.

...same as any other plugins you might build for your own use case. LabDAG comes with a few third-party plugins:

- `MATLAB Function` calls a local `.m` function on a trigger. Drop the file onto the canvas, add one row per argument and return value, and use `done` to trigger the next step. [MATLAB setup and peak example](docs/matlab-plugin.md)
- `Ponemah`: Reads live physiology parameters from DSI Ponemah over its TCP Remote Connection and exposes user-selected parameters via a `Stack`.
  - Filter by subject and channel. Nodes share a connection per address, reconnect after a disconnect, and emit an update trigger after each matching row.
  - Enable Remote Connection in Ponemah. The node defaults to `localhost` on port `6732`. The subject and channel fields match substrings. Use `connected` to monitor the connection.
- `BaslerCamera`: Captures live or triggered frames from Basler cameras via `pypylon`, with selectable camera metadata chunks and raw NumPy output.
  - Choose continuous capture, a software trigger, or a hardware trigger on a selected line. Set the camera serial number, pixel format, exposure, and gain. Use `frame_ready` to trigger downstream nodes after the frame outputs arrive.
  - Leave `serial` blank for a single camera. The `out` port supplies an 8-bit preview and `raw` supplies the original pixel values. Leave `exposure_us` and `gain` at `-1` to keep the camera settings. Metadata rows can report the transport block ID, camera timestamp in ticks, or a chunk the camera supports.

### Live mouse tracking

Launch the editor with `uv run --extra mouselite labdag`. For a Basler camera, use `uv run --extra basler --extra mouselite labdag`. Add one **MouseLite** node per camera and connect `Camera.out` or `BaslerCamera.out` to `image`. For a recording, connect `Video.out` directly to `MouseLite.image`.

On Windows, the standard install uses CPU-only PyTorch. To use an NVIDIA GPU, run these commands from the project root. The first installs MouseLite. The second asks uv to select PyTorch packages for the installed driver. [uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection)

```powershell
uv sync --extra mouselite
uv pip install --torch-backend auto --reinstall-package torch --reinstall-package torchvision torch torchvision
uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"
```

A result of `True` means PyTorch can use CUDA. Launch with `uv run --no-sync labdag` to keep those packages. A later `uv sync` restores the project's locked packages.

The node starts with Detection, Nano, and ByteTrack. Leave `max_mice` blank to track every mouse, or enter a positive whole number to limit the count. MouseLite downloads the default weights on first use. To use your own weights, select a file in `custom_weights` that matches the model and size. Detection and Segmentation offer four sizes. Segmentation adds a mask per mouse. Keypoints supplies pose coordinates and visibility when available. The tracker menu offers ByteTrack, SORT, OC-SORT, BoT-SORT, C-BIoU, and McByte. A `max_mice` value of 1 assigns ID 0 to the highest-scoring detection in each frame. [MouseLite models and trackers](https://github.com/juan-cobos/mouselite)

`threshold` sets the minimum detection confidence. `nms_threshold` controls how much overlap two detections can have before MouseLite suppresses one. Both accept values from 0 to 1 and default to 0.5. In Keypoints mode, each row exposes `keypoints_xy` and `keypoints_visible`.

1. Play the graph and use the annotated preview to identify each mouse. Add a row under `mice`, enter a label, and select its numeric ID. Each row has a `present` output and supplies its box, center, and detector score. Wire two centers to `Distance` to measure the distance in pixels.
2. With `max_mice` blank, a single bound row follows the mouse if the tracker gives it a new confirmed ID. The row keeps its label and sends measurements on that frame. If any frame in the session contains multiple detections, or you use multiple rows, each row follows its selected ID. When the mouse is absent or unconfirmed (ID −1), its row sends `present = false` and clears its measurements.
3. After an identity swap, select Unbound to release the old ID, then assign the correct ID. The change applies to future results. A saved graph keeps the labels and wires. The node increments `session` each time tracking starts over and restarts `frame_index` at zero. This happens on play or a change to the image source, model, model size, tracker, custom weights, or animal limit. Select the track IDs again for the new session.
4. The output handle on the `image` row (`out`) supplies the original image for each tracking result. Connect it to `SaveVideo.image` for clean frames, or use `annotated` for labeled frames. Record each mouse’s measurements from its row. Connect `session`, `frame_index`, `time_s`, and `skipped` to separate `Save CSV` columns to record a matching timeline.

In Segmentation mode, each mouse row sends a Shape from its `mask` output. Connect `MouseLite.out` to `Overlay.value` and the row’s `mask` to the overlay’s `shape` to draw the silhouette. Use the same wiring with the Mask node to keep the mouse’s pixels.

The node shows `Starting tracker` while a separate process loads the model and processes the first image. The status changes to `Tracking` when the first result arrives. Pause and play the graph to retry if startup stalls or the worker reports an error.

On play, MouseLite processes a still image selected on its input. A healthy live session waits for the next frame when you resume. After a failed or stalled start, MouseLite can retry the retained frame. A fresh frame takes precedence.

New images drive tracking. The node processes one image at a time and keeps the newest waiting image. Each result includes its zero-based input `frame_index`, its arrival `time_s` since play, and the cumulative count of frames skipped in its session. To keep the full camera stream, wire the camera directly to a second `SaveVideo` node.

## Writing a Custom Plugin

Drop a Python module or package into the plugins folder. The loader discovers every `Node` subclass automatically. Set `MENU = "category.subcategory"` on a module or node class to choose its menu path.

For deeper menus, use a dotted path such as `lab.sensors.pressure`. The editor groups nodes under Lab → Sensors → Pressure and shares those menus with other plugins that use the same path.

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

Override `figure()` to return a `QWidget` and `draw(figure)` to update it after `update()` runs. The editor embeds the widget inside the node with a resize handle.

If `draw()` raises an exception, the editor reports the error and keeps the canvas open. The preview can recover on the next update with valid inputs.

For an interactive figure, implement `bind_editor(scene)` on the widget. The editor places it above the stack so it can edit inputs and rows while the graph runs or pauses. [Shape editor example](labdag/geometry_editor.py)

## File Format

Saved `.dag` files are UTF-8 JSON documents that store:

- `nodes`: class path (`module.ClassName`), stack keys, encoded input values, locked ports, file selections, and canvas position/appearance.
- `links`: `[source_index, output_port, target_index, input_port]`.
- `chips`: chip hierarchy and saved chip references.
- `ties`: zip tie positions and wire lane order.

The canvas stores selected file paths. If a file moves, reopen the canvas and choose its new location on the input. Use an output node to keep data from a run. Local collections in List and Array and the row history in Table live in memory.
