"""Open Qt serial devices for line-oriented I/O."""

from PyQt6.QtCore import QIODevice
from PyQt6.QtSerialPort import QSerialPort, QSerialPortInfo


def open_port(port: str, baud_rate: float) -> QSerialPort:
    if not port:
        found = ", ".join(sorted(info.portName() for info in QSerialPortInfo.availablePorts()))
        raise ValueError(f"Enter a port. This computer has: {found or 'none'}.")
    link = QSerialPort(port)
    if not link.setBaudRate(int(baud_rate)) or not link.open(QIODevice.OpenModeFlag.ReadWrite):
        raise OSError(f"{port}: {link.errorString()}")
    return link
