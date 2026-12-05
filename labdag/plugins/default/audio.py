"""Process mono and multichannel sound and send Audio clips."""

import numpy as np

import labdag as ld
from labdag.audio import SAMPLE_RATE, Audio, AudioType, rate, samples, source_rate

MENU = "functions.audio"


class Gain(ld.Node):
    """Adds gain in decibels to every sample."""

    KIND = "labdag.gain"
    sound = ld.In(AudioType)
    decibels = ld.In(ld.Number)
    out = ld.Out(AudioType, like="sound")

    def update(self, ports):
        if self.sound is not None:
            data = samples(self.sound) * 10 ** (self.decibels / 20)
            self.out = Audio(data, source_rate(self.sound))


class Mix(ld.Node):
    """Sums tracks with a gain per track. Mono tracks contribute to each output channel."""

    KIND = "labdag.mix"
    tracks = ld.Stack(sound=ld.In(AudioType), gain=ld.In(ld.Number, 1.0))
    out = ld.Out(AudioType)

    def update(self, ports):
        entries = [track for track in self.tracks if track.sound is not None]
        rates = {track.sound.sample_rate for track in entries if isinstance(track.sound, Audio)}
        if len(rates) > 1:
            raise ValueError(
                "Audio tracks must have the same sample rate. Resample them before mixing."
            )
        tracks = [(samples(t.sound), t.gain) for t in entries]
        frames = max((len(data) for data, _ in tracks), default=0)
        widths = {data.shape[1] for data, _ in tracks if data.ndim == 2}
        if len(widths - {1}) > 1:
            raise ValueError("Multichannel tracks must have the same channel count.")
        shape = (frames, max(widths)) if widths else (frames,)
        mixed = np.zeros(shape, dtype=np.float32)
        for data, gain in tracks:
            if mixed.ndim == 2 and data.ndim == 1:
                data = data[:, None]
            mixed[: len(data)] += data * gain
        self.out = Audio(mixed, next(iter(rates), SAMPLE_RATE))


class Resample(ld.Node):
    """Resamples each array as one periodic clip. Rates are in hertz."""

    KIND = "labdag.resample"
    sound = ld.In(AudioType)
    input_rate = ld.In(ld.Number, SAMPLE_RATE)
    output_rate = ld.In(ld.Number, SAMPLE_RATE)
    out = ld.Out(AudioType, like="sound")

    def update(self, ports):
        if self.sound is None:
            return
        data = samples(self.sound)
        ratio = rate(self.output_rate) / source_rate(self.sound, self.input_rate)
        frames = len(data)
        count = max(1, round(frames * ratio)) if frames else 0
        if count != frames:
            bins = np.fft.rfft(data, axis=0)
            shared = min(frames, count)
            if shared % 2 == 0:
                # The real Nyquist bin splits on expansion and merges on reduction.
                bins[shared // 2] *= 0.5 if count > frames else 2
            data = np.fft.irfft(bins, n=count, axis=0) * (count / frames)
        self.out = Audio(data, self.output_rate)


class FrequencyFilter(ld.Node):
    """Passes Fourier bins below or above the cutoff in hertz, treating each array as one period."""

    KIND = "labdag.frequency_filter"
    sound = ld.In(AudioType)
    sample_rate = ld.In(ld.Number, SAMPLE_RATE)
    mode = ld.In(ld.Text, "Low pass", choices=("Low pass", "High pass"))
    cutoff = ld.In(ld.Number, 1000.0)
    out = ld.Out(AudioType, like="sound")

    def update(self, ports):
        if self.sound is None:
            return
        data = samples(self.sound)
        sample_rate = source_rate(self.sound, self.sample_rate)
        if not 0 <= self.cutoff <= sample_rate / 2:
            raise ValueError("Cutoff must lie between zero and half the sample rate.")
        if not data.size:
            self.out = Audio(data, sample_rate)
            return
        bins = np.fft.rfft(data, axis=0)
        hz = np.fft.rfftfreq(len(data), 1 / sample_rate)
        bins[hz > self.cutoff if self.mode == "Low pass" else hz < self.cutoff] = 0
        filtered = np.fft.irfft(bins, n=len(data), axis=0).astype(np.float32)
        self.out = Audio(filtered, sample_rate)
