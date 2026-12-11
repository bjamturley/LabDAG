# Plugin guide

Put a node class in a plugin module and give it a unique, stable `KIND`. The editor uses the class name for the menu and the kind for saved graphs. Each example below can serve as a plugin module. See the [entry point configuration](../README.md#plugin-packages).

## Processing node

Use `is_required=True` for inputs that a calculation needs. An explicit `None` default makes the graph wait for the first value. The graph calls `update` once all required inputs hold values. Read them as attributes inside the calculation.

```python
import labdag as ld


class Scale(ld.Node):
    """Multiply each measurement by the configured factor."""

    KIND = "example.scale"
    value = ld.In(ld.Number, None, is_required=True)
    factor = ld.In(ld.Number, 2.0, is_required=True)
    out = ld.Out(ld.Number, like="value")

    def update(self, ports: set[str]) -> None:
        self.out = self.value * self.factor
```

Each node and stack row receives its own deep copy of an input default. For a native Qt image, wrap the default in `labdag.media.images.Image(qimage)` to supply Python's deep-copy protocol. For another native value that lacks that protocol, override `initial_value(self)` on an `ld.In` subclass and return a fresh value. Wires still pass values by reference.

## Streaming hardware node

This receiver accepts one ASCII number per UDP datagram on the loopback interface. A local instrument driver can send measurements to port 5000. Set the port before play. The constructor builds local state, `start()` opens the socket, and `stop()` joins the reader and closes the socket. The reader posts each measurement to the graph thread, where `update()` sends it downstream.

```python
import socket
import threading

import labdag as ld


class Instrument(ld.Node):
    """Receive numeric samples from a local instrument driver."""

    KIND = "example.instrument"
    port = ld.In(ld.Number, 5000, low=1, high=65535)
    out = ld.Out(ld.Number)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.socket: socket.socket | None = None
        self.reader: threading.Thread | None = None
        self.stopped = threading.Event()
        self.sample = 0.0

    def start(self) -> None:
        port = self.port
        if port is None:
            raise ValueError("Set the UDP port before starting the receiver.")
        self.stopped.clear()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", int(port)))
        self.socket.settimeout(0.1)
        self.reader = threading.Thread(target=self.read, args=(self.socket,))
        self.reader.start()

    def read(self, stream: socket.socket) -> None:
        while not self.stopped.is_set():
            try:
                packet, _ = stream.recvfrom(1024)
            except TimeoutError:
                continue
            self.post(self.receive, packet)

    def receive(self, packet: bytes) -> None:
        self.sample = float(packet)
        self.touch("sample")

    def update(self, ports: set[str]) -> None:
        if "sample" in ports:
            self.out = self.sample

    def stop(self) -> None:
        self.stopped.set()
        if self.reader is not None:
            self.reader.join()
            self.reader = None
        if self.socket is not None:
            self.socket.close()
            self.socket = None
```

## Custom wire type and live preview

This type carries a voltage reading. An Array input receives the reading through an implicit cast. Convert also offers a Number conversion. Register the Python class so an Any output can identify the reading. The preview factory imports Qt when the editor opens the inspector.

```python
from dataclasses import dataclass

import numpy as np
import labdag as ld


@dataclass(frozen=True)
class Reading:
    volts: float


Voltage: ld.DataType[Reading] = ld.register_type(
    ld.DataType(
        "Example Voltage",
        color="#448c84",
        encode=lambda reading: reading.volts,
        decode=Reading,
    )
)
ld.register_python_type(Reading, Voltage)
ld.register_cast(Voltage, ld.Array, lambda reading: np.array([reading.volts]))
ld.register_converter(ld.Number, lambda reading: reading.volts, sources=(Voltage,))


def voltage_preview():
    from PyQt6.QtWidgets import QLabel

    label = QLabel()

    def display(value: Reading | None) -> None:
        label.setText("" if value is None else f"{value.volts:g} V")

    return label, display


ld.ui.register_preview(Voltage, voltage_preview)


class Voltmeter(ld.Node):
    """Wrap a numeric voltage in a Reading."""

    KIND = "example.voltmeter"
    volts = ld.In(ld.Number, is_required=True)
    out = ld.Out(Voltage)

    def update(self, ports: set[str]) -> None:
        self.out = Reading(self.volts)
```

Register a custom port editor with `ld.ui.register_editor(dtype, factory)`. Its factory takes the input descriptor and a callback that submits a value. It returns a widget and a callback that displays the current value.

If several plugins share an external package, define each `DataType` once in that package. Put its registration calls in a repeatable `register()` function and call it from each plugin module. If one plugin fails, the loader rolls back its registrations. The next plugin can register the same types from the cached package.

## Interactive figure

The editor calls `figure()` to create the widget and `draw(widget)` to refresh it. The button fires the same trigger that headless code can call with `node.fire("increment")`.

```python
import labdag as ld


class Counter(ld.Node):
    """Count trigger pulses and show the count on a button."""

    KIND = "example.counter"
    increment = ld.In(ld.Trigger)
    out = ld.Out(ld.Number)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.count = 0

    def update(self, ports: set[str]) -> None:
        if "increment" in ports:
            self.count += 1
        self.out = self.count

    def figure(self):
        from PyQt6.QtWidgets import QPushButton

        button = QPushButton()
        button.clicked.connect(lambda: self.fire("increment"))
        return button

    def draw(self, figure) -> None:
        figure.setText(f"Count {self.count}")
```

The public `labdag.widgets` module exports `ImageView`, `Chart`, `TableView`, `RecordView`, `GeometryEditor`, `MeshPreview`, `plot_waveform`, `line_editor`, `slider_editor`, `path_editor`, `beside`, and `icon_button`. Import widgets inside `figure()` or the factory when a plugin also supports headless use.
