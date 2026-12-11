"""Lines of text to and from a serial port."""

from __future__ import annotations

from PyQt6.QtCore import QIODevice
from PyQt6.QtSerialPort import QSerialPort, QSerialPortInfo

import labdag as ld

MENU = "system"


class Serial(ld.Node):
    """Reads lines from a serial port and writes the message as a line at each send.

    Port names the device, such as COM3 or /dev/ttyUSB0. Lines are UTF-8 and end with LF. The
    node drops a CR before the LF of a line it reads.
    """

    KIND = "labdag.serial"
    enabled = ld.In(ld.Bool)
    port = ld.In(ld.Text)
    baud_rate = ld.In(ld.Number, 9600)
    message = ld.In(ld.Text)
    send = ld.In(ld.Trigger)
    connected = ld.Out(ld.Bool)
    out = ld.Out(ld.Text)
    received = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.connection = None
        self.settings = None

    def start(self):
        settings = (self.port, self.baud_rate) if self.enabled else ()
        self.stop()
        self.settings = settings
        self.connected = False
        if settings:
            self.open(*settings)

    def update(self, ports: set[str]):
        settings = (self.port, self.baud_rate) if self.enabled else ()
        if self.settings != settings:
            self.graph.call(self.start)
        if "send" in ports:
            if self.connection is None:
                raise ValueError("Enable the port before sending.")
            if self.connection.write((self.message or "").encode() + b"\n") < 0:
                raise OSError(self.connection.errorString())

    def open(self, port: str | None, baud_rate: float | None):
        if not port:
            found = ", ".join(sorted(device.portName() for device in QSerialPortInfo.availablePorts()))
            raise ValueError(f"Enter a port. This computer has: {found or 'none'}.")
        if baud_rate is None:
            raise ValueError("Enter a baud rate.")
        connection = QSerialPort(port)
        if not connection.setBaudRate(int(baud_rate)) or not connection.open(QIODevice.OpenModeFlag.ReadWrite):
            raise OSError(f"{port}: {connection.errorString()}")
        self.connection = connection
        connection.readyRead.connect(self.read)
        connection.errorOccurred.connect(self.report_port_error)
        self.connected = True

    def read(self):
        connection = self.connection
        if connection is None:
            return
        while connection.canReadLine():
            self.post(self.receive, bytes(connection.readLine()), is_active=lambda: self.connection is connection)

    def receive(self, line: bytes):
        self.out = line.removesuffix(b"\n").removesuffix(b"\r").decode()
        self.received = True

    def report_port_error(self, error: QSerialPort.SerialPortError):
        connection = self.connection
        if connection is None:
            return
        if error != QSerialPort.SerialPortError.NoError:
            self.post(self.disconnect, connection.errorString(), is_active=lambda: self.connection is connection)

    def disconnect(self, message: str):
        self.stop()
        self.connected = False
        raise OSError(message)

    def stop(self):
        if self.connection is not None:
            connection, self.connection = self.connection, None
            connection.readyRead.disconnect(self.read)
            connection.errorOccurred.disconnect(self.report_port_error)
            connection.close()
