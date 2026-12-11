"""Read, clean, epoch, and average EEG and MEG recordings with MNE-Python.

Ports take seconds, hertz, and microvolts. Wires carry MNE's own objects, and each node shows
MNE's plot of the value it sends. Work that takes long on a long recording runs on worker
threads, and a figure keeps its plot until the next one is ready. Install with
'uv sync --extra mne'.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import partial

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

import labdag as ld
import mne
from labdag.media.images import ImagePreview, ImageType, ImageView
from labdag.node import SaveQueue
from labdag.plugins.mne._plots import Plot, render_image
from labdag.plugins.mne._steps import Step
from labdag.tables import Name, Table, TablePreview, TableType

MENU = "MNE"
mpl.use("Agg")
mne.set_log_level("ERROR")
mne.viz.set_browser_backend("matplotlib")

RecordingType: ld.DataType[mne.io.BaseRaw] = ld.DataType("Recording", color="#5c8fd6")
EpochsType: ld.DataType[mne.BaseEpochs] = ld.DataType(
    "Epochs",
    color="#d6a05c",
    load_file=mne.read_epochs,
    file_filter="Epochs (*epo.fif *epo.fif.gz);;All files (*)",
)
EvokedType: ld.DataType[mne.Evoked] = ld.DataType(
    "Evoked",
    color="#c36bd1",
    load_file=lambda path: mne.Evoked(path, condition=0),
    file_filter="Evoked (*ave.fif *ave.fif.gz);;All files (*)",
)
ld.register_python_type(mne.io.BaseRaw, RecordingType)
ld.register_python_type(mne.BaseEpochs, EpochsType)
ld.register_python_type(mne.Evoked, EvokedType)
# The wire types that an input for any MNE signal accepts.
SIGNAL = RecordingType | EpochsType | EvokedType
# The values that a SIGNAL wire carries.
MneSignal = mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked

# The factor that turns the SI unit of each kind of channel into microvolts, femtoteslas, or
# femtoteslas per centimeter.
SCALE = {"eeg": 1e6, "eog": 1e6, "ecg": 1e6, "emg": 1e6, "mag": 1e15, "grad": 1e13}
# The column of an MNE events array that holds the code of each event, after its sample and the
# code before it.
EVENT_CODE_COLUMN = 2
# The random seed of each ICA fit, which makes a fit repeatable.
ICA_SEED = 0
# The columns of the grid in which ICA maps its components.
ICA_COLUMNS = 5


def read_scales(signal: MneSignal | mne.time_frequency.Spectrum, picks: str | None = None) -> np.ndarray:
    """Returns the SCALE factor of each picked channel as a column."""
    return np.array([SCALE.get(channel_type, 1.0) for channel_type in signal.get_channel_types(picks)])[:, None]


def offer(node: ld.Node, port: str, names: Iterable[str]):
    """Lists names in a dropdown of a node, after a blank choice."""
    node.set_choices(port, ("", *names))


def offer_channels(node: Pick | BadChannels | Reference, signal: MneSignal) -> list[str]:
    """Offers the channels of the signal in each row of `channels` and returns the names chosen."""
    for entry in node.channels:
        offer(node, entry.format_port("name"), signal.ch_names)
    names = (entry.name for entry in node.channels)
    return [name for name in names if isinstance(name, str) and name]


class Recording(Plot[mne.io.BaseRaw], Step):
    """Reads a recording in any format that MNE knows by its file name."""

    KIND = "labdag.mne.recording"
    path = ld.FileInput(".fif", ".edf", ".bdf", ".gdf", ".vhdr", ".set", ".cnt")
    out = ld.Out(RecordingType)

    def update(self, _ports: set[str]):
        if self.path:
            self.compute(partial(mne.io.read_raw, preload=True), self.path)
        else:
            self.end_request()
            if self.sent:
                self.out = None


class Filter(Plot[mne.io.BaseRaw], Step):
    """Keeps the frequencies from low to high and removes the notch frequency with its harmonics.

    Leave a field blank to skip that part.
    """

    KIND = "labdag.mne.filter"
    signal = ld.In(RecordingType)
    low = ld.In(ld.Number, None)
    high = ld.In(ld.Number, None)
    notch = ld.In(ld.Number, None)
    out = ld.Out(RecordingType, like="signal")

    def update(self, _ports: set[str]):
        if self.signal is not None:
            self.compute(self.filter_recording, self.signal, self.low, self.high, self.notch)
        else:
            self.end_request()

    @staticmethod
    def filter_recording(
        recording: mne.io.BaseRaw, low: float | None, high: float | None, notch: float | None
    ) -> mne.io.BaseRaw:
        filtered = recording.copy()
        if low is not None or high is not None:
            filtered.filter(low, high)
        if notch is not None:
            filtered.notch_filter(np.arange(notch, filtered.info["sfreq"] / 2, notch))
        return filtered


class Resample(Plot[MneSignal], Step):
    """Changes the sampling rate to a number of samples per second."""

    KIND = "labdag.mne.resample"
    signal = ld.In(SIGNAL)
    rate = ld.In(ld.Number, 250, is_required=True)
    out = ld.Out(ld.Any, like="signal")

    def update(self, _ports: set[str]):
        if self.signal is not None:
            self.compute(lambda signal, rate: signal.copy().resample(rate), self.signal, self.rate)
        else:
            self.end_request()


class Crop(Plot[MneSignal], Step):
    """Keeps the samples from begin to end, in seconds. A blank field keeps that end."""

    KIND = "labdag.mne.crop"
    signal = ld.In(SIGNAL)
    begin = ld.In(ld.Number, None)
    end = ld.In(ld.Number, None)
    out = ld.Out(ld.Any, like="signal")

    def update(self, _ports: set[str]):
        if self.signal is None:
            self.end_request()
            return
        begin = self.signal.times[0] if self.begin is None else self.begin
        self.compute(lambda signal, end: signal.copy().crop(begin, end), self.signal, self.end)


class Pick(Plot[MneSignal], Step):
    """Keeps the channels you list. A blank list keeps every channel."""

    KIND = "labdag.mne.pick"
    signal = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    out = ld.Out(ld.Any, like="signal")

    def update(self, _ports: set[str]):
        if self.signal is None:
            self.end_request()
            return
        names = offer_channels(self, self.signal)
        self.compute(lambda signal: signal.copy().pick(names) if names else signal, self.signal)


class Montage(Plot[MneSignal], Step):
    """Gives each channel the position that a standard cap layout assigns to its name.

    Scalp maps and interpolation need positions. A channel that the layout lacks gets none.
    """

    KIND = "labdag.mne.montage"
    signal = ld.In(SIGNAL)
    layout = ld.In(ld.Text, "colin27_1020", choices=tuple(mne.channels.get_builtin_montages()))
    out = ld.Out(ld.Any, like="signal")

    def update(self, _ports: set[str]):
        if self.signal is not None:
            self.compute(
                lambda signal, layout: signal.copy().set_montage(layout, on_missing="ignore"),
                self.signal,
                self.layout,
            )
        else:
            self.end_request()

    def plot(self, value: MneSignal) -> Figure:
        return value.plot_sensors(show_names=True, show=False)


class BadChannels(Plot[MneSignal], Step):
    """Marks the channels you list as bad. Interpolate rebuilds each from its neighbors.

    MNE excludes bad channels from references, component fits, and averages.
    """

    KIND = "labdag.mne.bad_channels"
    signal = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    interpolate = ld.In(ld.Bool, default=True)
    out = ld.Out(ld.Any, like="signal")

    def update(self, _ports: set[str]):
        if self.signal is not None:
            # A blank interpolate leaves the bad channels as they are.
            self.compute(
                partial(self.mark_bads, should_interpolate=bool(self.interpolate)),
                self.signal,
                offer_channels(self, self.signal),
            )
        else:
            self.end_request()

    @staticmethod
    def mark_bads(signal: MneSignal, names: list[str], *, should_interpolate: bool) -> MneSignal:
        marked = signal.copy()
        marked.info["bads"] += names
        return marked.interpolate_bads() if should_interpolate else marked


class Reference(Plot[MneSignal], Step):
    """References EEG to the mean of the channels you list, or of every channel for a blank list."""

    KIND = "labdag.mne.reference"
    signal = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    out = ld.Out(ld.Any, like="signal")

    def update(self, _ports: set[str]):
        if self.signal is not None:
            names = offer_channels(self, self.signal) or "average"
            self.compute(lambda signal: signal.copy().set_eeg_reference(names), self.signal)
        else:
            self.end_request()


class ICA(Plot[mne.io.BaseRaw | mne.BaseEpochs], Step):
    """Splits the signal into independent components and removes the ones you list.

    The figure maps each component on the scalp, or traces each one if the channels lack
    positions. List the numbers of the blink and heartbeat components under exclude. The fit runs
    in the background, and the figure stays blank until it finishes. Filter out the drift below
    1 Hz first.
    """

    KIND = "labdag.mne.ica"
    signal = ld.In(RecordingType | EpochsType)
    components = ld.In(ld.Number, 15, is_required=True)
    exclude = ld.Stack(component=ld.In(ld.Number, None))
    out = ld.Out(ld.Any, like="signal")

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        # The signal and the component count of the latest request for a fit.
        self.job = None
        # The fit of that job, once the worker thread finishes it.
        self.fit = None

    def update(self, ports: set[str]):
        if self.signal is None:
            self.job = self.fit = None
            self.end_request()
            return
        if self.job is None or ports & {"signal", "components"}:
            self.job = job = self.signal, int(self.components)
            self.fit = self.out = None
            fit = mne.preprocessing.ICA(job[1], random_state=ICA_SEED).fit
            self.compute(fit, job[0], done=self.store_fit)
        if self.fit is not None:
            numbers = (entry.component for entry in self.exclude)
            self.fit.exclude = [int(number) for number in numbers if isinstance(number, int | float)]
            self.compute(lambda fit, signal: fit.apply(signal.copy()), self.fit, self.signal)

    def store_fit(self, fit: mne.preprocessing.ICA):
        self.fit = fit
        self.touch()

    def stop(self):
        # A fit that the pause interrupts starts again at the next play.
        if self.job is not None and self.fit is None:
            self.job = None
        super().stop()

    def plot(self, value: mne.io.BaseRaw | mne.BaseEpochs) -> Figure:
        # The worker can reach a plot after a new signal discards the fit.
        fit = self.fit
        if fit is None:
            raise ValueError("The fit of the components is still running.")
        if value.get_montage() is None:
            return fit.plot_sources(value, show=False, show_scrollbars=False)
        rows = math.ceil(fit.n_components_ / ICA_COLUMNS)
        return fit.plot_components(nrows=rows, ncols=ICA_COLUMNS, show=False)


def read_events(recording: mne.io.BaseRaw) -> tuple[np.ndarray, dict[str, int]]:
    """Reads events from annotations, or from the trigger channel of a recording without any."""
    if len(recording.annotations):
        return mne.events_from_annotations(recording)
    events = mne.find_events(recording)
    return events, {str(code): code for code in np.unique(events[:, EVENT_CODE_COLUMN])}


class Events(TablePreview):
    """Lists the time in seconds and the label of each event in a recording."""

    KIND = "labdag.mne.events"
    recording = ld.In(RecordingType)
    out = ld.Out(TableType)

    def update(self, _ports: set[str]):
        raw = self.recording
        if raw is None:
            return
        events, codes = read_events(raw)
        labels = {code: label for label, code in codes.items()}
        times = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
        self.out = Table({"time": times, "label": [labels[code] for code in events[:, EVENT_CODE_COLUMN]]})


class Epoch(Plot[mne.BaseEpochs], Step):
    """Cuts a trial from `before` seconds ahead of each event to `after` seconds past it.

    Uses the events of the recording unless a table with a time and a label column arrives on
    events. Baseline subtracts the mean of the samples before the event. Reject drops each trial
    whose EEG swings by more than that many microvolts.
    """

    KIND = "labdag.mne.epoch"
    recording = ld.In(RecordingType)
    events = ld.In(TableType)
    before = ld.In(ld.Number, 0.2, is_required=True)
    after = ld.In(ld.Number, 0.5, is_required=True)
    baseline = ld.In(ld.Bool, default=True)
    reject = ld.In(ld.Number, None)
    out = ld.Out(EpochsType)

    def update(self, _ports: set[str]):
        raw = self.recording
        if raw is None:
            self.end_request()
            return
        if self.events is None:
            events, codes = read_events(raw)
        else:
            labels = [str(label) for label in self.events["label"]]
            codes = {label: code for code, label in enumerate(dict.fromkeys(labels), 1)}
            samples = raw.first_samp + raw.time_as_index(self.events["time"], use_rounding=True)
            events = np.column_stack([samples, np.zeros_like(samples), [codes[label] for label in labels]])
        self.compute(
            partial(
                mne.Epochs,
                baseline=(None, 0) if self.baseline else None,
                reject=None if self.reject is None else {"eeg": self.reject / SCALE["eeg"]},
                preload=True,
            ),
            raw,
            events,
            codes,
            -self.before,
            self.after,
        )


class Average(Plot[mne.Evoked]):
    """Averages the trials of one condition, or every trial for a blank choice."""

    KIND = "labdag.mne.average"
    epochs = ld.In(EpochsType, is_required=True)
    condition = Name()
    out = ld.Out(EvokedType)

    def update(self, _ports: set[str]):
        offer(self, "condition", self.epochs.event_id)
        self.out = (self.epochs[self.condition] if self.condition else self.epochs).average()


class Contrast(Plot[mne.Evoked]):
    """Subtracts the second response from the first."""

    KIND = "labdag.mne.contrast"
    first = ld.In(EvokedType, is_required=True)
    second = ld.In(EvokedType, is_required=True)
    out = ld.Out(EvokedType)

    def update(self, _ports: set[str]):
        self.out = mne.combine_evoked([self.first, self.second], [1, -1])


class Topomap(ImagePreview, Step, ld.Node[ImageView]):
    """Maps a response on the scalp at each time you list, in seconds.

    For a blank list, MNE spreads the maps over the response.
    """

    KIND = "labdag.mne.topomap"
    evoked = ld.In(EvokedType)
    times = ld.Stack(time=ld.In(ld.Number, None))
    out = ld.Out(ImageType)

    def update(self, _ports: set[str]):
        if self.evoked is None:
            self.end_request()
            return
        times = [entry.time for entry in self.times if entry.time is not None]
        self.compute(render_image, partial(self.evoked.plot_topomap, times or "auto", show=False))


class Spectrum(Plot[mne.time_frequency.Spectrum], Step):
    """Estimates the power of each channel at each frequency from low to high.

    Power is in microvolts squared per hertz for EEG. Epochs give the mean over trials.
    """

    KIND = "labdag.mne.spectrum"
    signal = ld.In(SIGNAL)
    low = ld.In(ld.Number, 1, is_required=True)
    high = ld.In(ld.Number, 40, is_required=True)
    frequencies = ld.Out(ld.Array)
    power = ld.Out(ld.Array)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.spectrum: mne.time_frequency.Spectrum | None = None

    def update(self, _ports: set[str]):
        if self.signal is not None:
            self.compute(self.estimate_spectrum, self.signal, self.low, self.high)
        else:
            self.end_request()

    @staticmethod
    def estimate_spectrum(signal: MneSignal, low: float, high: float) -> mne.time_frequency.Spectrum:
        if isinstance(signal, mne.BaseEpochs):
            return signal.compute_psd(fmin=low, fmax=high).average()
        return signal.compute_psd(fmin=low, fmax=high)

    def send(self, value: object):
        # A failed estimate sends None.
        spectrum = value if isinstance(value, mne.time_frequency.Spectrum) else None
        self.spectrum = spectrum
        if spectrum is None:
            self.frequencies = self.power = None
        else:
            power = spectrum.get_data() * read_scales(spectrum) ** 2
            self.frequencies, self.power = spectrum.freqs, power

    def read_plotted_value(self) -> mne.time_frequency.Spectrum | None:
        return self.spectrum

    def plot(self, value: mne.time_frequency.Spectrum) -> Figure:
        return value.plot(show=False)


class Samples(Step):
    """Sends the samples of one channel, or of every channel for a blank choice.

    Time is in seconds. Samples are in microvolts for EEG and in femtoteslas for MEG.
    """

    KIND = "labdag.mne.samples"
    signal = ld.In(SIGNAL)
    channel = Name()
    time = ld.Out(ld.Array)
    samples = ld.Out(ld.Array)

    def update(self, _ports: set[str]):
        if self.signal is None:
            self.end_request()
            return
        offer(self, "channel", self.signal.ch_names)
        self.compute(self.scale_samples, self.signal, self.channel or None)

    @staticmethod
    def scale_samples(signal: MneSignal, picks: str | None) -> tuple[np.ndarray, np.ndarray]:
        return signal.times, np.squeeze(signal.get_data(picks) * read_scales(signal, picks))

    def send(self, value: object):
        # A failed read sends None.
        self.time, self.samples = value if isinstance(value, tuple) else (None, None)


class Measure(ld.Node):
    """Measures a response between begin and end, in seconds.

    Takes one channel, or the mean of every channel for a blank choice. The peak is the sample
    farthest from zero, and latency is its time.
    """

    KIND = "labdag.mne.measure"
    evoked = ld.In(EvokedType, is_required=True)
    channel = Name()
    begin = ld.In(ld.Number, 0.0)
    end = ld.In(ld.Number, 0.5)
    mean = ld.Out(ld.Number)
    peak = ld.Out(ld.Number)
    latency = ld.Out(ld.Number)

    def update(self, _ports: set[str]):
        offer(self, "channel", self.evoked.ch_names)
        picks = self.channel or None
        window = self.evoked.copy().crop(self.begin, self.end)
        samples = (window.get_data(picks) * read_scales(window, picks)).mean(axis=0)
        peak_index = np.abs(samples).argmax()
        self.mean, self.peak, self.latency = samples.mean(), samples[peak_index], window.times[peak_index]


class Save(ld.Node):
    """Writes a recording, epochs, or a response to a FIF file each time save fires.

    A worker thread writes the file. A pause waits until each file holds the data of its
    latest save.
    """

    KIND = "labdag.mne.save"
    signal = ld.In(SIGNAL)
    path = ld.In(ld.Path)
    save = ld.In(ld.Trigger)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.saves = SaveQueue(self)

    def update(self, ports: set[str]):
        if "save" not in ports or self.signal is None:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        self.saves.add(self.path, partial(self.signal.save, self.path, overwrite=True))

    def stop(self):
        self.saves.finish()
