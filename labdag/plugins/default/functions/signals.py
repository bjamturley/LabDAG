"""Process and measure signals of one or more channels."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy

import labdag as ld
from labdag.signals import SAMPLE_RATE, Signal, SignalType, rate

FILTER_TYPES = {
    "Low pass": "lowpass",
    "High pass": "highpass",
    "Band pass": "bandpass",
    "Notch": "bandstop",
}


class Gain(ld.Node):
    """Adds gain in decibels to every sample."""

    KIND = "labdag.gain"
    signal = ld.In(SignalType, is_required=True)
    decibels = ld.In(ld.Number, is_required=True)
    out = ld.Out(SignalType, like="signal")

    def update(self, _ports: set[str]):
        source = Signal.of(self.signal)
        self.out = replace(source, samples=source.samples * 10 ** (self.decibels / 20))


class Mix(ld.Node):
    """Sums tracks with a gain per track. Mono tracks contribute to each output channel."""

    KIND = "labdag.mix"
    tracks = ld.Stack(signal=ld.In(SignalType), gain=ld.In(ld.Number, 1.0, is_required=True))
    out = ld.Out(SignalType)

    def update(self, _ports: set[str]):
        entries = [
            (signal, track.gain) for track in self.tracks if isinstance(signal := track.signal, Signal | np.ndarray)
        ]
        rates = {signal.sample_rate for signal, _ in entries if isinstance(signal, Signal)}
        if len(rates) > 1:
            raise ValueError("Tracks must have the same sample rate. Resample them before mixing.")
        tracks = [(Signal.of(signal).samples, gain) for signal, gain in entries]
        frames = max((len(data) for data, _ in tracks), default=0)
        widths = {data.shape[1] for data, _ in tracks if data.ndim > 1}
        if len(widths - {1}) > 1:
            raise ValueError("Multichannel tracks must have the same channel count.")
        shape = (frames, max(widths)) if widths else (frames,)
        mixed = np.zeros(shape, dtype=np.float32)
        for data, gain in tracks:
            samples = data[:, None] if mixed.ndim > 1 and data.ndim == 1 else data
            mixed[: len(samples)] += samples * gain
        self.out = Signal(mixed, next(iter(rates), SAMPLE_RATE))


class Resample(ld.Node):
    """Resamples each block as one periodic signal. Rates are in hertz.

    The input rate applies to a plain array. A signal supplies its own rate.
    """

    KIND = "labdag.resample"
    signal = ld.In(SignalType, is_required=True)
    input_rate = ld.In(ld.Number, SAMPLE_RATE, is_required=True)
    output_rate = ld.In(ld.Number, SAMPLE_RATE, is_required=True)
    out = ld.Out(SignalType, like="signal")

    def update(self, _ports: set[str]):
        source = Signal.of(self.signal, self.input_rate)
        samples = source.samples
        ratio = rate(self.output_rate) / source.sample_rate
        frames = len(samples)
        count = max(1, round(frames * ratio)) if frames else 0
        if count != frames:
            samples = scipy.signal.resample(samples, count, axis=0)
        self.out = replace(source, samples=samples, sample_rate=self.output_rate)


class FrequencyFilter(ld.Node):
    """Filters successive blocks with a Butterworth filter. Cutoffs are in hertz.

    Band pass keeps the band between cutoff and high cutoff. Notch rejects that band.
    The sample rate applies to a plain array. A signal supplies its own rate.
    Stream settings take effect on the next block. Each channel keeps its filter history
    until the graph pauses or the source, filter settings, rate, or channel layout changes.
    A file selected on this node starts from rest on each edit.
    """

    KIND = "labdag.frequency_filter"
    signal = ld.In(SignalType)
    sample_rate = ld.In(ld.Number, SAMPLE_RATE, is_required=True)
    mode = ld.In(ld.Text, "Low pass", choices=tuple(FILTER_TYPES), is_required=True)
    cutoff = ld.In(ld.Number, 1000.0, is_required=True)
    high_cutoff = ld.In(ld.Number, 2000.0)
    out = ld.Out(SignalType, like="signal")

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.settings = None
        self.sos = None
        self.state = None

    def hidden_ports(self) -> set[str]:
        return set() if self.mode in ("Band pass", "Notch") else {"high_cutoff"}

    def start(self):
        self.settings = None

    def update(self, ports: set[str]):
        if self.signal is None:
            self.settings = None
            return
        sources = self.graph.sources(self, "signal")
        file_input = "signal" in self.files and not sources
        if "signal" not in ports and not file_input:
            return
        source = Signal.of(self.signal, self.sample_rate)
        data, sample_rate = source.samples, source.sample_rate
        band = self.mode in ("Band pass", "Notch")
        edges = (self.cutoff, self.high_cutoff) if band else self.cutoff
        settings = self.mode, edges, sample_rate, data.shape[1:], source.channels, sources
        if file_input or settings != self.settings:
            self.settings = None
            if not 0 < self.cutoff < sample_rate / 2:
                raise ValueError("Cutoff must be above zero and below half the sample rate.")
            if band and (self.high_cutoff is None or not self.cutoff < self.high_cutoff < sample_rate / 2):
                raise ValueError("High cutoff must be above cutoff and below half the sample rate.")
            self.sos = scipy.signal.butter(4, edges, FILTER_TYPES[self.mode], fs=sample_rate, output="sos")
            self.state = np.zeros((len(self.sos), 2, *data.shape[1:]))
            self.settings = settings
        if data.size:
            if not np.isfinite(data).all():
                raise ValueError("Samples must be finite.")
            data, self.state = scipy.signal.sosfilt(self.sos, data, axis=0, zi=self.state)
        self.out = replace(source, samples=data)


class Spectrum(ld.Node):
    """Estimates one-sided power density per channel with a Hann window on each block.

    Frequencies are in hertz and power is in squared sample units per hertz.
    Each row holds one frequency bin. Multichannel blocks keep one column per channel.
    The sample rate applies to a plain array. A signal supplies its own rate.
    """

    KIND = "labdag.spectrum"
    signal = ld.In(SignalType, is_required=True)
    sample_rate = ld.In(ld.Number, SAMPLE_RATE, is_required=True)
    frequencies = ld.Out(ld.Array)
    power = ld.Out(ld.Array)

    def update(self, _ports: set[str]):
        source = Signal.of(self.signal, self.sample_rate)
        data = source.samples
        if len(data):
            self.frequencies, self.power = scipy.signal.periodogram(
                data, fs=source.sample_rate, window="hann", detrend=False, axis=0
            )
        else:
            self.frequencies, self.power = np.empty(0), np.empty_like(data)


def channel_samples(signal: Signal | np.ndarray, channel: float) -> np.ndarray:
    """Read one channel by its zero-based index."""
    source = Signal.of(signal)
    if not float(channel).is_integer() or not 0 <= channel < source.width:
        raise ValueError(f"Choose a whole channel index from 0 to {source.width - 1}.")
    data = source.samples
    return data if data.ndim == 1 else data[:, int(channel)]


class Peaks(ld.Node):
    """Finds local maxima of the absolute samples in one channel of each block.

    indexes count from zero within the block. Each peak needs a neighbor on both sides.
    Prominence sets the minimum rise above the surrounding baseline in sample units.
    Distance sets the minimum separation in samples.
    """

    KIND = "labdag.peaks"
    signal = ld.In(SignalType, is_required=True)
    channel = ld.In(ld.Number, 0, low=0, is_required=True)
    prominence = ld.In(ld.Number, 0.0, low=0, is_required=True)
    distance = ld.In(ld.Number, 1, low=1, is_required=True)
    indexes = ld.Out(ld.Array)
    heights = ld.Out(ld.Array)

    def update(self, _ports: set[str]):
        data = np.abs(channel_samples(self.signal, self.channel))
        indexes, _ = scipy.signal.find_peaks(data, prominence=self.prominence, distance=self.distance)
        self.indexes, self.heights = indexes, data[indexes]


class Level(ld.Node):
    """Measures RMS and absolute peak amplitude in one channel of each block.

    The dBFS output expresses RMS in decibels relative to an amplitude of one.
    Silence and empty blocks give zero amplitude and negative infinity dBFS.
    """

    KIND = "labdag.level"
    signal = ld.In(SignalType, is_required=True)
    channel = ld.In(ld.Number, 0, low=0, is_required=True)
    rms = ld.Out(ld.Number)
    peak = ld.Out(ld.Number)
    dbfs = ld.Out(ld.Number)

    def update(self, _ports: set[str]):
        data = channel_samples(self.signal, self.channel)
        rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64)))) if data.size else 0.0
        self.rms = rms
        self.peak = float(np.max(np.abs(data), initial=0))
        self.dbfs = float(20 * np.log10(rms)) if rms else -np.inf
