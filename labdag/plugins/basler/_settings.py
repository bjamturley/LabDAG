"""Camera-specific input editors and GenICam feature discovery."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isclose, log
from numbers import Real
from typing import TYPE_CHECKING

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtWidgets import QLabel, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget

import labdag as ld
from labdag.ports import EMPTY_CHOICES
from labdag.ui.editors import make_choice_editor, make_line_editor, place_side_by_side

if TYPE_CHECKING:
    from collections.abc import Callable

    from pypylon import pylon

# The saved value of a camera number that keeps the camera's own setting.
USE_CAMERA = -1.0
# The status of the serial editor while a scan runs.
SEARCHING = "Searching…"
# The decimal places of the frame rate limits that the editor offers. The lower limit rounds up
# and the upper limit rounds down, so both stay inside the range that the camera accepts.
FRAME_RATE_LOW_DECIMALS = 6
FRAME_RATE_HIGH_DECIMALS = 4
# The significant digits of the lower and the upper frame rate limit in the editor's label.
FRAME_RATE_LOW_DIGITS = 5
FRAME_RATE_HIGH_DIGITS = 6
# The decimal places of a frame rate that the slider sends.
FRAME_RATE_SLIDER_DECIMALS = 2
# The decimal places of the camera's current frame rate in the editor.
FRAME_RATE_CURRENT_DECIMALS = 4
# The significant digits of any other value that a slider without a step sends.
SLIDER_DIGITS = 6
# The positions of a slider whose range has no step or uses a log scale.
SLIDER_POSITIONS = 10000
# The ratio of the upper to the lower exposure limit from which the slider uses a log scale.
LOG_SCALE_RATIO = 100
# The fraction of a step by which a value can miss the camera's increment and still pass, to absorb
# floating-point rounding.
STEP_TOLERANCE = 1e-8
# The narrowest and the widest text field of a camera number, in pixels.
FIELD_MIN_WIDTH = 80
FIELD_MAX_WIDTH = 105
# The narrowest slider of a camera number, in pixels.
SLIDER_MIN_WIDTH = 120


class CameraChoice(ld.In[str | None]):
    """Accepts any saved value before the selected camera reports its choices.

    The serial accepts any value.
    """

    def restore(self, value: object) -> str:
        return str(value)

    def check(self, value: object):
        if self.name != "serial" and self.choices and tuple(self.choices) != EMPTY_CHOICES:
            super().check(value)


class DeviceInput(CameraChoice):
    """Scans for cameras when its editor first shows, when the selection changes, and on Refresh."""

    refresh: Callable
    status = ""

    def make_editor(self, send: Callable) -> tuple[QWidget, Callable]:
        if self.name == "serial":
            box, display = make_choice_editor(self, send)
            button = QPushButton("Refresh")
            button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            box.setAccessibleName("Camera serial number")
            button.clicked.connect(lambda: self.refresh(should_force=True))
            field = place_side_by_side(box, button)
        else:
            field, display = make_line_editor(str, send)

        def show(value: object):
            self.refresh()
            display(value)
            if self.name == "serial":
                button.setEnabled(self.status != SEARCHING)
                button.setText(SEARCHING if self.status == SEARCHING else "Refresh")
                field.setToolTip(self.status or "Refresh connected cameras and supported settings")

        return field, show


@dataclass(frozen=True)
class Limits:
    low: float
    high: float
    step: float | None
    current: float | None = None

    def format_bounds(self) -> str:
        def format_number(value: float) -> str:
            return f"{int(value):,}" if float(value).is_integer() else f"{value:,}"

        bounds = f"{format_number(self.low)} to {format_number(self.high)}"
        if self.step:
            bounds += f" · step {self.step:g}"
        return bounds


class CameraNumber(ld.In[float | None]):
    limits: Limits | None = None

    def check(self, value: object):
        if value == USE_CAMERA or self.limits is None or not isinstance(value, Real):
            return
        number, limits = float(value), self.limits
        if not limits.low <= number <= limits.high:
            raise ValueError(f"{self.name} expects {limits.format_bounds()}.")
        if limits.step:
            steps = (number - limits.low) / limits.step
            if not isclose(steps, round(steps), abs_tol=STEP_TOLERANCE):
                raise ValueError(f"{self.name} expects {limits.format_bounds()}.")

    def make_editor(self, send: Callable) -> tuple[QWidget, Callable]:
        def parse(text: str) -> float:
            value = float(text)
            self.check(value)
            return value

        edit, display = make_line_editor(parse, send)
        edit.setMinimumWidth(FIELD_MIN_WIDTH)
        edit.setMaximumWidth(FIELD_MAX_WIDTH)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimumWidth(SLIDER_MIN_WIDTH)
        slider.setAccessibleName(self.name.replace("_", " "))
        label = QLabel()
        reset = QPushButton("Use camera")
        reset.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        reset.setToolTip("Clear this graph's override and use the camera setting")
        reset.clicked.connect(lambda: send(USE_CAMERA))
        field = QWidget()
        layout = QVBoxLayout(field)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(place_side_by_side(slider, edit))
        layout.addWidget(place_side_by_side(label, reset))
        limits = None
        is_logarithmic = False

        def move(position: int):
            if not limits or not slider.maximum():
                return
            fraction = position / slider.maximum()
            if is_logarithmic:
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
                if self.name == "frame_rate":
                    value = round(value, FRAME_RATE_SLIDER_DECIMALS)
                else:
                    value = float(f"{value:.{SLIDER_DIGITS}g}")
                value = max(limits.low, min(limits.high, value))
            send(value)

        slider.valueChanged.connect(move)

        def show(value: object):
            nonlocal limits, is_logarithmic
            limits = self.limits
            # Both editors show the camera's current value in place of the saved USE_CAMERA.
            is_using_camera = value == USE_CAMERA
            reset.setEnabled(not is_using_camera)
            if is_using_camera:
                value = limits.current if limits else None
                if limits is not None and value is not None and self.name == "frame_rate":
                    value = min(limits.high, max(limits.low, round(value, FRAME_RATE_CURRENT_DECIMALS)))
            edit.setPlaceholderText("Camera" if is_using_camera else "")
            if isinstance(value, float):
                value = int(value) if value.is_integer() else value
            display(str(value) if value is not None else None)
            slider.setEnabled(bool(limits and limits.high > limits.low))
            label.setVisible(limits is not None)
            if limits is None:
                return
            span = limits.high - limits.low
            # Wide exposure ranges need finer control near the short end.
            is_logarithmic = self.name == "exposure_us" and 0 < limits.low <= limits.high / LOG_SCALE_RATIO
            if self.name == "frame_rate":
                label.setText(f"{limits.low:.{FRAME_RATE_LOW_DIGITS}g} to {limits.high:.{FRAME_RATE_HIGH_DIGITS}g} fps")
            else:
                label.setText(limits.format_bounds() + (" · log scale" if is_logarithmic else ""))
            with QSignalBlocker(slider):
                slider.setRange(
                    0, round(span / limits.step) if limits.step and not is_logarithmic else SLIDER_POSITIONS
                )
                number = value if isinstance(value, int | float) else limits.low
                if span > 0 and not slider.isSliderDown():
                    number = min(limits.high, max(limits.low, number))
                    fraction = (
                        log(number / limits.low) / log(limits.high / limits.low)
                        if is_logarithmic
                        else ((number - limits.low) / span)
                    )
                    slider.setValue(round(fraction * slider.maximum()))

        field.setToolTip("Drag or type to override the camera setting")
        return field, show


class FrameRate:
    """An acquisition rate limit for the duration of a continuous capture."""

    def __init__(self, camera: pylon.InstantCamera):
        from pypylon import genicam

        nodes = camera.GetNodeMap()

        def find_readable(*names: str) -> pylon.FloatParameter | None:
            for name in names:
                node = nodes.GetNode(name)
                if genicam.IsReadable(node):
                    return node
            return None

        self.control = find_readable("AcquisitionFrameRate", "AcquisitionFrameRateAbs")
        enable = nodes.GetNode("AcquisitionFrameRateEnable")
        self.enable: pylon.BooleanParameter | None = enable if genicam.IsReadable(enable) else None
        self.resulting_rate = find_readable(
            "BslResultingAcquisitionFrameRate", "ResultingFrameRate", "ResultingFrameRateAbs"
        )
        self.original_rate = self.control.Value if self.control is not None else None
        self.is_originally_enabled = self.enable.Value if self.enable is not None else None
        self.is_overridden = False

    def read_limits(self, *, should_measure: bool = False) -> Limits | None:
        control = self.control
        if control is None:
            return None
        low, high = control.Min, control.Max
        step = control.GetInc() if control.HasInc() else None
        resulting_rate = self.resulting_rate
        current = resulting_rate.Value if resulting_rate is not None and resulting_rate.Value > 0 else control.Value
        # On older ace models Max is a register limit, far above the sensor rate.
        if resulting_rate is not None and self.enable is not None:
            is_capped = self.enable.Value
            # Editor discovery only reads the camera. Capture setup lifts a rate limit that the
            # camera holds, measures, and puts the limit back.
            has_lifted_cap = is_capped and should_measure and self.enable.TrySetValue(False)
            try:
                if not is_capped or has_lifted_cap:
                    actual = resulting_rate.Value
                    if low <= actual < high:
                        high = low + floor((actual - low) / step) * step if step else actual
                    if not is_capped:
                        current = high
            finally:
                if has_lifted_cap:
                    self.enable.Value = True
        # Rounding inward keeps low below high in a range wider than both rounding steps.
        if not step and high - low > 10**-FRAME_RATE_LOW_DECIMALS + 10**-FRAME_RATE_HIGH_DECIMALS:
            low = ceil(low * 10**FRAME_RATE_LOW_DECIMALS) / 10**FRAME_RATE_LOW_DECIMALS
            high = floor(high * 10**FRAME_RATE_HIGH_DECIMALS) / 10**FRAME_RATE_HIGH_DECIMALS
        return Limits(low, high, step, current)

    def set_rate(self, rate: float):
        if rate == USE_CAMERA:
            self.restore()
            return
        if self.control is None:
            raise ValueError("This camera lacks frame rate control. Select Use camera to continue.")
        self.is_overridden = True
        if self.enable is not None and not self.enable.Value:
            self.enable.Value = True
        self.control.Value = rate

    def restore(self):
        if self.is_overridden and self.control is not None:
            self.control.Value = self.original_rate
            if self.enable is not None:
                self.enable.Value = self.is_originally_enabled
            self.is_overridden = False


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

        def read_options(name: str) -> tuple[str, ...]:
            node = nodes.GetNode(name)
            return tuple(node.Symbolics) if genicam.IsAvailable(node) else ()

        def read_limits(*names: str) -> Limits | None:
            for name in names:
                node = nodes.GetNode(name)
                if genicam.IsReadable(node):
                    # Integer nodes always have an increment and lack HasInc.
                    step = node.GetInc() if not hasattr(node, "HasInc") or node.HasInc() else None
                    if name == "ExposureTimeAbs" and not step:
                        # Older ace cameras expose the increment only on the raw control.
                        raw = nodes.GetNode("ExposureTimeRaw")
                        if genicam.IsReadable(raw) and (raw.Min, raw.Max) == (node.Min, node.Max):
                            step = raw.GetInc()
                    return Limits(node.Min, node.Max, step, node.Value)
            return None

        sources = read_options("TriggerSource") if "FrameStart" in read_options("TriggerSelector") else ()
        return cls(
            read_options("PixelFormat"),
            sources,
            read_options("ChunkSelector"),
            read_limits("ExposureTime", "ExposureTimeAbs"),
            read_limits("Gain", "GainRaw"),
            FrameRate(camera).read_limits(),
        )
