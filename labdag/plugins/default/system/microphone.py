"""Live audio from a selected microphone."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

import labdag as ld
from labdag.plugins.default._devices import CaptureSource
from labdag.signals import SAMPLE_RATE, Signal, SignalType
from labdag.widgets import Chart, plot_waveform

if TYPE_CHECKING:
    from collections.abc import Iterator

    import sounddevice as sd

MENU = "system"


class Microphone(CaptureSource[int], ld.Node[Chart]):
    """Sends each block of `block_size` mono samples as a signal at the chosen sample rate."""

    KIND = "labdag.microphone"
    block_size = ld.In(ld.Number, 1024)
    sample_rate = ld.In(ld.Number, SAMPLE_RATE)
    out = ld.Out(SignalType)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.dropped = 0
        self.overflows = 0
        # The values of dropped and overflows at the last report.
        self.reported = (0, 0)
        self.settings = None
        self.stream = None

    def list_devices(self) -> Iterator[tuple[str, int]]:
        import sounddevice as sd

        try:
            for index, device in enumerate(sd.query_devices()):
                if not device["max_input_channels"]:
                    continue
                name = device["name"]
                if device["hostapi"] != sd.default.hostapi:
                    host = sd.query_hostapis(device["hostapi"])
                    name = f"{name} ({host['name']})"
                yield name, index
        except sd.PortAudioError as error:
            raise OSError(str(error)) from error

    def start(self):
        self.stop()
        block_size, rate = self.block_size, self.sample_rate
        if block_size is None or not float(block_size).is_integer() or block_size <= 0:
            raise ValueError("Block size must be a positive whole number.")
        if rate is None or not isfinite(rate) or rate <= 0:
            raise ValueError("Sample rate must be a positive, finite number.")

        import sounddevice as sd

        capture = {
            "device": self.resolve_device(),
            "samplerate": rate,
            "channels": 1,
            "dtype": "float32",
        }
        try:
            sd.check_input_settings(**capture)
        except sd.PortAudioError as error:
            raise ValueError(f"Cannot capture at {rate:g} Hz: {error}") from error

        def is_current() -> bool:
            return self.stream is stream

        def publish(channel: np.ndarray):
            self.report_loss()
            self.out = Signal(channel, rate)

        def record(block: np.ndarray, frames: int, _time: object, status: sd.CallbackFlags):
            if not is_current():
                return
            if status and status.input_overflow:
                self.overflows += 1
            if not self.post(publish, block[:, 0].copy(), is_active=is_current, should_block=False):
                self.dropped += frames

        stream = sd.InputStream(
            **capture,
            blocksize=int(block_size),
            callback=record,
        )
        self.stream = stream
        self.dropped = self.overflows = 0
        self.reported = (0, 0)
        try:
            stream.start()
        except Exception:
            self.stop()
            raise
        self.settings = block_size, rate, self.device

    def update(self, _ports: set[str]):
        if self.settings != (self.block_size, self.sample_rate, self.device):
            self.graph.call(self.start)

    def stop(self):
        self.settings = None
        if self.stream is not None:
            stream, self.stream = self.stream, None
            stream.close()
            self.report_loss()

    def report_loss(self):
        dropped, overflows = self.dropped, self.overflows
        previous_dropped, previous_overflows = self.reported
        if (dropped, overflows) == self.reported:
            return
        self.reported = dropped, overflows
        messages = []
        if dropped != previous_dropped:
            messages.append(f"The graph backlog dropped {dropped - previous_dropped} samples.")
        if overflows != previous_overflows:
            messages.append("The input device dropped audio samples during capture.")
        self.report(" ".join(messages))

    def make_figure(self) -> Chart:
        return Chart(has_bars=False, has_dots=False)

    def draw(self, figure: Chart):
        plot_waveform(figure, self.out)
