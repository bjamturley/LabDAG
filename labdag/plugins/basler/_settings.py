"""Camera-specific input editors and GenICam feature discovery."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isclose, log
from numbers import Real
from typing import TYPE_CHECKING

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtWidgets import QLabel, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget

import labdag as ld
from labdag.ui.widgets import beside, choice_editor, line_editor

if TYPE_CHECKING:
    from collections.abc import Callable

    from pypylon import pylon

# The decimal places of the frame rate limits that the editor offers. The lower limit rounds up
# and the upper limit rounds down, so both stay inside the range that the camera accepts.
FRAME_RATE_LOW_DECIMALS = 6
FRAME_RATE_HIGH_DECIMALS = 4


class CameraChoice(ld.In[str | None]):
    """Keep settings loadable before the selected camera has been queried."""

    def restore(self, value: object) -> str:
        return str(value)

    def check(self, value: object) -> None:
        if self.name != "serial" and self.choices and tuple(self.choices) != ("",):
            super().check(value)


class DeviceInput(CameraChoice):
    """Refresh the device list on first display, selection changes, and manual refresh."""

    refresh: Callable
    status = ""

    def make_editor(self, send: Callable) -> tuple[QWidget, Callable]:
        if self.name == "serial":
            box, display = choice_editor(self, send)
            button = QPushButton("Refresh")
            button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            box.setAccessibleName("Camera serial number")
            button.clicked.connect(lambda: self.refresh(force=True))
            field = beside(box, button)
        else:
            field, display = line_editor(str, send)

        def show(value: object) -> None:
            self.refresh()
            display(value)
            if self.name == "serial":
                button.setEnabled(self.status != "Searching…")
                button.setText("Searching…" if self.status == "Searching…" else "Refresh")
                field.setToolTip(self.status or "Refresh connected cameras and supported settings")

        return field, show


@dataclass(frozen=True)
class Limits:
    low: float
    high: float
    step: float | None
    current: float | None = None

    def label(self) -> str:
        def number(value: float) -> str:
            return f"{int(value):,}" if float(value).is_integer() else f"{value:,}"

        bounds = f"{number(self.low)} to {number(self.high)}"
        if self.step:
            bounds += f" · step {self.step:g}"
        return bounds


class CameraNumber(ld.In[float | None]):
    limits: Limits | None = None

    def check(self, value: object) -> None:
        if value == -1 or self.limits is None or not isinstance(value, Real):
            return
        number, limits = float(value), self.limits
        if not limits.low <= number <= limits.high:
            raise ValueError(f"{self.name} expects {limits.label()}.")
        if limits.step:
            steps = (number - limits.low) / limits.step
            if not isclose(steps, round(steps), abs_tol=1e-8):
                raise ValueError(f"{self.name} expects {limits.label()}.")

    def make_editor(self, send: Callable) -> tuple[QWidget, Callable]:
        def parse(text: str) -> float:
            value = float(text)
            self.check(value)
            return value

        edit, display = line_editor(parse, send)
        edit.setMinimumWidth(80)
        edit.setMaximumWidth(105)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimumWidth(120)
        slider.setAccessibleName(self.name.replace("_", " "))
        label = QLabel()
        reset = QPushButton("Use camera")
        reset.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        reset.setToolTip("Clear this graph's override and use the camera setting")
        reset.clicked.connect(lambda: send(-1.0))
        field = QWidget()
        layout = QVBoxLayout(field)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(beside(slider, edit))
        layout.addWidget(beside(label, reset))
        limits = None
        logarithmic = False

        def move(position: int) -> None:
            if not limits or not slider.maximum():
                return
            fraction = position / slider.maximum()
            if logarithmic:
                value = limits.low * (limits.high / limits.low) ** fraction
                if limits.step:
                    value = limits.low + round((value - limits.low) / limits.step) * limits.step
            elif limits.step:
                value = limits.low + position * limits.step
            else:
                value = limits.low + fraction * (limits.high - limits.low)
            if position == 0:
                value = limits.low
            elif position == slider.maximum():
                value = limits.high
            elif not limits.step:
                value = round(value, 2) if self.name == "frame_rate" else float(f"{value:.6g}")
                value = max(limits.low, min(limits.high, value))
            send(value)

        slider.valueChanged.connect(move)

        def show(value: object) -> None:
            nonlocal limits, logarithmic
            limits = self.limits
            # Keep the saved sentinel separate from the value shown in both editors.
            using_camera = value == -1
            reset.setEnabled(not using_camera)
            if using_camera:
                value = limits.current if limits else None
                if limits is not None and value is not None and self.name == "frame_rate":
                    value = min(limits.high, max(limits.low, round(value, 4)))
            edit.setPlaceholderText("Camera" if using_camera else "")
            if isinstance(value, float):
                value = int(value) if value.is_integer() else value
            display(str(value) if value is not None else None)
            slider.setEnabled(bool(limits and limits.high > limits.low))
            label.setVisible(limits is not None)
            if limits is None:
                return
            span = limits.high - limits.low
            # Wide exposure ranges need finer control near the short end.
            logarithmic = self.name == "exposure_us" and 0 < limits.low <= limits.high / 100
            if self.name == "frame_rate":
                label.setText(f"{limits.low:.5g} to {limits.high:.6g} fps")
            else:
                label.setText(limits.label() + (" · log scale" if logarithmic else ""))
            with QSignalBlocker(slider):
                slider.setRange(0, round(span / limits.step) if limits.step and not logarithmic else 10000)
                number = value if isinstance(value, int | float) else limits.low
                if span > 0 and not slider.isSliderDown():
                    number = min(limits.high, max(limits.low, number))
                    fraction = (
                        log(number / limits.low) / log(limits.high / limits.low)
                        if logarithmic
                        else ((number - limits.low) / span)
                    )
                    slider.setValue(round(fraction * slider.maximum()))

        field.setToolTip("Drag or type to override the camera setting")
        return field, show


class FrameRate:
    """An acquisition rate limit for the duration of a continuous capture."""

    def __init__(self, camera: pylon.InstantCamera) -> None:
        from pypylon import genicam

        nodes = camera.GetNodeMap()

        def readable(*names: str) -> pylon.FloatParameter | None:
            for name in names:
                node = nodes.GetNode(name)
                if genicam.IsReadable(node):
                    return node
            return None

        self.control = readable("AcquisitionFrameRate", "AcquisitionFrameRateAbs")
        enable = nodes.GetNode("AcquisitionFrameRateEnable")
        self.enable: pylon.BooleanParameter | None = enable if genicam.IsReadable(enable) else None
        self.result = readable("BslResultingAcquisitionFrameRate", "ResultingFrameRate", "ResultingFrameRateAbs")
        self.original = self.control.Value if self.control is not None else None
        self.enabled = self.enable.Value if self.enable is not None else None
        self.changed = False

    def limits(self, *, measure: bool = False) -> Limits | None:
        control = self.control
        if control is None:
            return None
        low, high = control.Min, control.Max
        step = control.GetInc() if control.HasInc() else None
        current = self.result.Value if self.result is not None and self.result.Value > 0 else control.Value
        # On older ace models Max is a register limit, far above the sensor rate.
        if self.result is not None and self.enable is not None:
            capped = self.enable.Value
            # Keep editor discovery read-only. During capture setup, measure without
            # a pre-existing rate limit and immediately put that limit back.
            uncapped = capped and measure and self.enable.TrySetValue(False)
            try:
                if not capped or uncapped:
                    actual = self.result.Value
                    if low <= actual < high:
                        high = low + floor((actual - low) / step) * step if step else actual
                    if not capped:
                        current = high
            finally:
                if uncapped:
                    self.enable.Value = True
        # Rounding inward keeps low below high in a range wider than both rounding steps.
        if not step and high - low > 10**-FRAME_RATE_LOW_DECIMALS + 10**-FRAME_RATE_HIGH_DECIMALS:
            low = ceil(low * 10**FRAME_RATE_LOW_DECIMALS) / 10**FRAME_RATE_LOW_DECIMALS
            high = floor(high * 10**FRAME_RATE_HIGH_DECIMALS) / 10**FRAME_RATE_HIGH_DECIMALS
        return Limits(low, high, step, current)

    def set_rate(self, rate: float) -> None:
        if rate == -1:
            self.restore()
            return
        if self.control is None:
            raise ValueError("This camera does not support frame rate control. Select Use camera to continue.")
        self.changed = True
        if self.enable is not None and not self.enable.Value:
            self.enable.Value = True
        self.control.Value = rate

    def restore(self) -> None:
        if self.changed and self.control is not None:
            self.control.Value = self.original
            if self.enable is not None:
                self.enable.Value = self.enabled
            self.changed = False


@dataclass(frozen=True)
class Features:
    formats: tuple[str, ...]
    sources: tuple[str, ...]
    chunks: tuple[str, ...]
    exposure: Limits | None
    gain: Limits | None
    frame_rate: Limits | None = None

    @classmethod
    def read(cls, camera: pylon.InstantCamera) -> Features:
        from pypylon import genicam

        nodes = camera.GetNodeMap()

        def options(name: str) -> tuple[str, ...]:
            node = nodes.GetNode(name)
            return tuple(node.Symbolics) if genicam.IsAvailable(node) else ()

        def limits(*names: str) -> Limits | None:
            for name in names:
                node = nodes.GetNode(name)
                if genicam.IsReadable(node):
                    step = node.GetInc() if not hasattr(node, "HasInc") or node.HasInc() else None
                    if name == "ExposureTimeAbs" and not step:
                        # Older ace cameras expose the increment only on the raw control.
                        raw = nodes.GetNode("ExposureTimeRaw")
                        if genicam.IsReadable(raw) and (raw.Min, raw.Max) == (node.Min, node.Max):
                            step = raw.GetInc()
                    return Limits(node.Min, node.Max, step, node.Value)
            return None

        sources = options("TriggerSource") if "FrameStart" in options("TriggerSelector") else ()
        return cls(
            options("PixelFormat"),
            sources,
            options("ChunkSelector"),
            limits("ExposureTime", "ExposureTimeAbs"),
            limits("Gain", "GainRaw"),
            FrameRate(camera).limits(),
        )
