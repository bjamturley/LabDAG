"""Device pickers for audio and video nodes."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable
from typing import Generic, TypeVar

import labdag as ld

SYSTEM_DEFAULT = "System default"
# The capture device that a node opens.
DeviceT = TypeVar("DeviceT")


class Device(ld.In):
    """Keep the saved device name when the device is offline."""

    def restore(self, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Expected a device name.")  # noqa: TRY004 - Port conversion reports invalid input with ValueError.
        return value


class CaptureSource(ld.Node, Generic[DeviceT]):
    """Resolve a saved device choice against the current capture devices."""

    device = Device(ld.Text, SYSTEM_DEFAULT, choices=(SYSTEM_DEFAULT,), should_sort_choices=False)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.refresh_devices()

    def available_devices(self) -> Iterable[tuple[str, DeviceT]]:
        """Yield a display name and a capture device for each available input."""
        raise NotImplementedError

    def device_key(self, label: str, _device: DeviceT, /) -> str:
        """Return the value to save for this choice."""
        return label

    def refresh_devices(self) -> dict[str, DeviceT | None]:
        try:
            available = list(self.available_devices())
        except (ImportError, OSError) as error:
            logging.getLogger(__name__).warning("Device discovery failed: %s", error)
            available = []
        names = Counter(name for name, _ in available)
        numbered = Counter()
        choices = {}
        for name, device in available:
            label = name
            if names[name] > 1 or name == SYSTEM_DEFAULT:
                # The label starts as a device name, so the loop numbers it at least once.
                while label in names:
                    numbered[name] += 1
                    label = f"{name} ({numbered[name]})"
            choices[label] = device
        labels = {SYSTEM_DEFAULT: SYSTEM_DEFAULT}
        devices: dict[str, DeviceT | None] = {SYSTEM_DEFAULT: None}
        for label in sorted(choices, key=str.casefold):
            device = choices[label]
            key = self.device_key(label, device)
            labels[key] = label
            devices[key] = device
        self.set_choices("device", labels)
        return devices

    def selected_device(self) -> DeviceT | None:
        devices = self.refresh_devices()
        if self.device not in devices:
            raise ValueError(f"Device {self.device!r} is unavailable.")
        return devices[self.device]
