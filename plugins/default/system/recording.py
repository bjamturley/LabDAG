"""Live audio from the default microphone."""

from functools import partial
from math import isfinite

import numpy as np

import labdag as ld
from labdag.audio import SAMPLE_RATE

MENU = "system"


class Microphone(ld.Node):
    """Sends each block of mono samples as a 1D array at the chosen capture rate."""

    samples = ld.In(ld.Number, 1024)
    sample_rate = ld.In(ld.Number, SAMPLE_RATE)
    out = ld.Out(ld.Array)
    stream = None

    def start(self):
        self.graph.touch(self)

    def update(self, ports):
        settings = self.samples, self.sample_rate
        if self.stream is not None and self.settings == settings:
            return
        self.stop()
        samples, rate = settings
        if not float(samples).is_integer() or samples <= 0:
            raise ValueError("Samples must be a positive whole number.")
        if not isfinite(rate) or rate <= 0:
            raise ValueError("Sample rate must be a positive, finite number.")

        import sounddevice as sd

        capture = {"samplerate": rate, "channels": 1, "dtype": "float32"}
        try:
            sd.check_input_settings(**capture)
        except sd.PortAudioError as error:
            raise ValueError(f"Cannot capture at {rate:g} Hz: {error}") from error

        def current():
            return self.stream is stream

        def publish(block):
            self.report_loss()
            self.out = block

        def record(data, frames, time, status):
            if not current():
                return
            if status and status.input_overflow:
                self.overflows += 1
            if not self.graph.queue(
                partial(publish, data[:, 0].copy()), self, active=current, block=False
            ):
                self.dropped += frames

        stream = sd.InputStream(
            **capture,
            blocksize=int(samples),
            callback=record,
        )
        self.stream = stream
        self.settings = settings
        self.dropped = self.overflows = 0
        self.reported = (0, 0)
        try:
            stream.start()
        except Exception:
            self.stop()
            raise

    def stop(self):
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
        self.graph.failed("Microphone: " + " ".join(messages))

    def figure(self):
        from ..figures import Chart

        return Chart(bars=False, dots=False)

    def draw(self, figure):
        block = self.sent.get("out")
        figure.plot([], block if block is not None else np.empty(0))
