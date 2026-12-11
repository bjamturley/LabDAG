import labdag as ld

"""Exchange messages with devices and services."""

MAX_PORT = 65535

CLIENT_TIMEOUT_SECONDS = 10


def port_number(value: float | None, *, local: bool = False) -> int:
    low = 0 if local else 1
    if value is None or not low <= value <= MAX_PORT or int(value) != value:
        raise ValueError(f"Port must be a whole number from {low} to {MAX_PORT}.")
    return int(value)


def publish(node: ld.Node, **outputs: object):
    """Deliver a message and its trigger in the same graph turn."""
    for name, value in outputs.items():
        node.emit(name, value)
