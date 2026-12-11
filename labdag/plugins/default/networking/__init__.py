"""Exchange messages with devices and services."""

import labdag as ld

# TCP and UDP carry port numbers in 16-bit fields.
MAX_PORT = 65535

# Seconds that an HTTP request or a TCP client connection waits on the network before it fails.
CLIENT_TIMEOUT_SECONDS = 10


def to_port_number(value: float | None, *, is_local: bool = False) -> int:
    """Returns the value as a port number. Raises ValueError unless it is a whole number in the port range.

    A local port accepts zero, which asks the OS to choose a port.
    """
    low = 0 if is_local else 1
    if value is None or not low <= value <= MAX_PORT or int(value) != value:
        raise ValueError(f"Port must be a whole number from {low} to {MAX_PORT}.")
    return int(value)


def publish(node: ld.Node, **outputs: object):
    """Emits the outputs, such as a received value and its trigger, in one graph turn."""
    for name, value in outputs.items():
        node.emit(name, value)
