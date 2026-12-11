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

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.link = None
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
            if self.link is None:
                raise ValueError("Enable the port before sending.")
            if self.link.write((self.message or "").encode() + b"\n") < 0:
                raise OSError(self.link.errorString())

    def open(self, port: str | None, baud_rate: float | None):
        if not port:
            found = ", ".join(sorted(device.portName() for device in QSerialPortInfo.availablePorts()))
            raise ValueError(f"Enter a port. This computer has: {found or 'none'}.")
        if baud_rate is None:
            raise ValueError("Enter a baud rate.")
        link = QSerialPort(port)
        if not link.setBaudRate(int(baud_rate)) or not link.open(QIODevice.OpenModeFlag.ReadWrite):
            raise OSError(f"{port}: {link.errorString()}")
        self.link = link
        link.readyRead.connect(self.read)
        link.errorOccurred.connect(self.port_error)
        self.connected = True

    def read(self):
        link = self.link
        if link is None:
            return
        while link.canReadLine():
            self.post(self.receive, bytes(link.readLine()), active=lambda: self.link is link)

    def receive(self, line: bytes):
        self.out = line.removesuffix(b"\n").removesuffix(b"\r").decode()
        self.received = True

    def port_error(self, error: QSerialPort.SerialPortError):
        link = self.link
        if link is None:
            return
        if error != QSerialPort.SerialPortError.NoError:
            self.post(self.lose, link.errorString(), active=lambda: self.link is link)

    def lose(self, message: str):
        self.stop()
        self.connected = False
        raise OSError(message)

    def stop(self):
        if self.link is not None:
            link, self.link = self.link, None
            link.readyRead.disconnect(self.read)
            link.errorOccurred.disconnect(self.port_error)
            link.close()
