"""Process and measure signals of one or more channels."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy

import labdag as ld
from labdag.signals import SAMPLE_RATE, Signal, SignalType, check_sample_rate

# The scipy.signal.butter band type of each filter mode.
FILTER_TYPES = {
    "Low pass": "lowpass",
    "High pass": "highpass",
    "Band pass": "bandpass",
    "Notch": "bandstop",
}
# The modes that pass or reject the band between cutoff and high cutoff.
BAND_MODES = ("Band pass", "Notch")
# The order of the Butterworth filter, which sets how steeply it rolls off beyond each cutoff.
FILTER_ORDER = 4
# scipy.signal.sosfilt keeps two delay states per second-order section.
SECTION_STATES = 2
# A tenfold change in amplitude spans 20 decibels.
DECIBELS_PER_DECADE = 20


class Gain(ld.Node):
    """Adds gain in decibels to every sample."""

    KIND = "labdag.gain"
    signal = ld.In(SignalType, is_required=True)
    decibels = ld.In(ld.Number, is_required=True)
    out = ld.Out(SignalType, like="signal")

    def update(self, _ports: set[str]):
        source = Signal.wrap(self.signal)
        self.out = replace(source, samples=source.samples * 10 ** (self.decibels / DECIBELS_PER_DECADE))


class Mix(ld.Node):
    """Sums tracks with a gain per track. Mono tracks contribute to each output channel."""

    KIND = "labdag.mix"
    tracks = ld.Stack(signal=ld.In(SignalType), gain=ld.In(ld.Number, 1.0, is_required=True))
    out = ld.Out(SignalType)

    def update(self, _ports: set[str]):
        weighted = [
            (track.signal, track.gain) for track in self.tracks if isinstance(track.signal, Signal | np.ndarray)
        ]
        rates = {signal.sample_rate for signal, _ in weighted if isinstance(signal, Signal)}
        if len(rates) > 1:
            raise ValueError("Tracks must have the same sample rate. Resample them before mixing.")
        tracks = [(Signal.wrap(signal).samples, gain) for signal, gain in weighted]
        frames = max((len(samples) for samples, _ in tracks), default=0)
        widths = {samples.shape[1] for samples, _ in tracks if samples.ndim > 1}
        if len(widths - {1}) > 1:
            raise ValueError("Multichannel tracks must have the same channel count.")
        shape = (frames, max(widths)) if widths else (frames,)
        mixed = np.zeros(shape, dtype=np.float32)
        for samples, gain in tracks:
            columns = samples[:, None] if mixed.ndim > 1 and samples.ndim == 1 else samples
            mixed[: len(columns)] += columns * gain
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
        source = Signal.wrap(self.signal, self.input_rate)
        samples = source.samples
        check_sample_rate(self.output_rate)
        ratio = self.output_rate / source.sample_rate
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
    When you choose a file on this node, each edit filters the whole file again from rest.
    """

    KIND = "labdag.frequency_filter"
    signal = ld.In(SignalType)
    sample_rate = ld.In(ld.Number, SAMPLE_RATE, is_required=True)
    mode = ld.In(ld.Text, "Low pass", choices=tuple(FILTER_TYPES), is_required=True)
    cutoff = ld.In(ld.Number, 1000.0, is_required=True)
    high_cutoff = ld.In(ld.Number, 2000.0)
    out = ld.Out(SignalType, like="signal")

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.settings = None
        self.sos = None
        self.state = None

    def find_hidden_ports(self) -> set[str]:
        return set() if self.mode in BAND_MODES else {"high_cutoff"}

    def start(self):
        self.settings = None

    def update(self, ports: set[str]):
        if self.signal is None:
            self.settings = None
            return
        sources = self.graph.find_sources(self, "signal")
        is_file_input = "signal" in self.files and not sources
        if "signal" not in ports and not is_file_input:
            return
        source = Signal.wrap(self.signal, self.sample_rate)
        samples, sample_rate = source.samples, source.sample_rate
        is_band = self.mode in BAND_MODES
        edges = (self.cutoff, self.high_cutoff) if is_band else self.cutoff
        settings = self.mode, edges, sample_rate, samples.shape[1:], source.channels, sources
        if is_file_input or settings != self.settings:
            self.settings = None
            if not 0 < self.cutoff < sample_rate / 2:
                raise ValueError("Cutoff must be above zero and below half the sample rate.")
            if is_band and (self.high_cutoff is None or not self.cutoff < self.high_cutoff < sample_rate / 2):
                raise ValueError("High cutoff must be above cutoff and below half the sample rate.")
            self.sos = scipy.signal.butter(FILTER_ORDER, edges, FILTER_TYPES[self.mode], fs=sample_rate, output="sos")
            self.state = np.zeros((len(self.sos), SECTION_STATES, *samples.shape[1:]))
            self.settings = settings
        if samples.size:
            if not np.isfinite(samples).all():
                raise ValueError("Samples must be finite.")
            samples, self.state = scipy.signal.sosfilt(self.sos, samples, axis=0, zi=self.state)
        self.out = replace(source, samples=samples)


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
        source = Signal.wrap(self.signal, self.sample_rate)
        samples = source.samples
        if len(samples):
            self.frequencies, self.power = scipy.signal.periodogram(
                samples, fs=source.sample_rate, window="hann", detrend=False, axis=0
            )
        else:
            self.frequencies, self.power = np.empty(0), np.empty_like(samples)


def read_channel(signal: Signal | np.ndarray, channel: float) -> np.ndarray:
    """Returns the samples of one channel by its zero-based index."""
    source = Signal.wrap(signal)
    if not float(channel).is_integer() or not 0 <= channel < source.width:
        raise ValueError(f"Choose a whole channel index from 0 to {source.width - 1}.")
    samples = source.samples
    return samples if samples.ndim == 1 else samples[:, int(channel)]


class Peaks(ld.Node):
    """Finds local maxima of the absolute samples in one channel of each block.

    Indexes count from zero within the block. Each peak needs a neighbor on both sides.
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
        magnitudes = np.abs(read_channel(self.signal, self.channel))
        indexes, _ = scipy.signal.find_peaks(magnitudes, prominence=self.prominence, distance=self.distance)
        self.indexes, self.heights = indexes, magnitudes[indexes]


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
        samples = read_channel(self.signal, self.channel)
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if samples.size else 0.0
        self.rms = rms
        self.peak = float(np.max(np.abs(samples), initial=0))
        self.dbfs = float(DECIBELS_PER_DECADE * np.log10(rms)) if rms else -np.inf
