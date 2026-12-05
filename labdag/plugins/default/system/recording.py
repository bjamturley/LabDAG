"""Live audio from a selected microphone."""

from math import isfinite

import labdag as ld
from labdag.devices import CaptureSource
from labdag.signals import SAMPLE_RATE, Signal, SignalType

MENU = "system"


class Microphone(CaptureSource):
    """Sends each block of mono samples as a signal at the chosen capture rate."""

    KIND = "labdag.microphone"
    samples = ld.In(ld.Number, 1024)
    sample_rate = ld.In(ld.Number, SAMPLE_RATE)
    out = ld.Out(SignalType)
    stream = None

    def available_devices(self):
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
        self.touch()

    def update(self, ports):
        settings = self.samples, self.sample_rate, self.device
        if self.stream is not None and self.settings == settings:
            return
        self.stop()
        samples, rate, _ = settings
        if not float(samples).is_integer() or samples <= 0:
            raise ValueError("Samples must be a positive whole number.")
        if not isfinite(rate) or rate <= 0:
            raise ValueError("Sample rate must be a positive, finite number.")

        import sounddevice as sd

        capture = {
            "device": self.selected_device(),
            "samplerate": rate,
            "channels": 1,
            "dtype": "float32",
        }
        try:
            sd.check_input_settings(**capture)
        except sd.PortAudioError as error:
            raise ValueError(f"Cannot capture at {rate:g} Hz: {error}") from error

        def current():
            return self.stream is stream

        def publish(block):
            self.report_loss()
            self.out = Signal(block, rate)

        def record(data, frames, time, status):
            if not current():
                return
            if status and status.input_overflow:
                self.overflows += 1
            if not self.post(publish, data[:, 0].copy(), active=current, block=False):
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
        self.report(" ".join(messages))

    def figure(self):
        from ..figures import Chart

        return Chart(bars=False, dots=False)

    def draw(self, figure):
        from ..figures import plot_waveform

        plot_waveform(figure, self.sent.get("out"))
