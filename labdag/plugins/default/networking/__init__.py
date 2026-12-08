"""Exchange messages with devices and services."""

CLIENT_TIMEOUT_SECONDS = 10


def port_number(value, *, local=False):
    low = 0 if local else 1
    if value is None or not low <= value <= 65535 or int(value) != value:
        raise ValueError(f"Port must be a whole number from {low} to 65535.")
    return int(value)


def publish(node, **outputs):
    """Deliver a message and its trigger in the same graph turn."""
    for name, value in outputs.items():
        node.emit(name, value)
