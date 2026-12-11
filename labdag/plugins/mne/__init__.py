"""Read, clean, epoch, and average EEG and MEG recordings with MNE-Python.

Ports take seconds, hertz, and microvolts. Wires carry MNE's own objects, and each node shows
MNE's plot of the value it sends. Work that takes long on a long recording runs on worker
threads, and a figure keeps its plot until the next one is ready. Install with
'uv sync --extra mne'.
"""

from __future__ import annotations

from functools import partial

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

import labdag as ld
import mne
from labdag.media.images import ImagePreview, ImageType, ImageView
from labdag.node import SaveQueue
from labdag.plugins.mne._plots import Plot, picture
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
SIGNAL = RecordingType | EpochsType | EvokedType
# The values that a SIGNAL wire carries.
Signal = mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked

# The factor that turns the SI unit of each kind of channel into microvolts, femtoteslas, or
# femtoteslas per centimeter.
SCALE = {"eeg": 1e6, "eog": 1e6, "ecg": 1e6, "emg": 1e6, "mag": 1e15, "grad": 1e13}


def scale(data: Signal | mne.time_frequency.Spectrum, picks: str | None = None) -> np.ndarray:
    """Lists the factor of each picked channel as a column."""
    return np.array([SCALE.get(kind, 1.0) for kind in data.get_channel_types(picks)])[:, None]


def offer(node: ld.Node, port: str, names: list[str]):
    """Lists names in a dropdown of a node, after a blank choice."""
    node.set_choices(port, ("", *names))


def chosen(node: Pick | BadChannels | Reference, data: Signal) -> list[str]:
    """Offers the channels of the data in each row of `channels` and lists the names chosen."""
    for row in node.channels:
        offer(node, row.port("name"), data.ch_names)
    return [name for row in node.channels if isinstance(name := row.name, str) and name]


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
    data = ld.In(RecordingType)
    low = ld.In(ld.Number, None)
    high = ld.In(ld.Number, None)
    notch = ld.In(ld.Number, None)
    out = ld.Out(RecordingType, like="data")

    def update(self, _ports: set[str]):
        if self.data is not None:
            self.compute(self.filtered, self.data, self.low, self.high, self.notch)
        else:
            self.end_request()

    @staticmethod
    def filtered(data: mne.io.BaseRaw, low: float | None, high: float | None, notch: float | None) -> mne.io.BaseRaw:
        data = data.copy()
        if low is not None or high is not None:
            data.filter(low, high)
        if notch is not None:
            data.notch_filter(np.arange(notch, data.info["sfreq"] / 2, notch))
        return data


class Resample(Plot[Signal], Step):
    """Changes the sampling rate to a number of samples per second."""

    KIND = "labdag.mne.resample"
    data = ld.In(SIGNAL)
    rate = ld.In(ld.Number, 250, is_required=True)
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is not None:
            self.compute(lambda data, rate: data.copy().resample(rate), self.data, self.rate)
        else:
            self.end_request()


class Crop(Plot[Signal], Step):
    """Keeps the samples from begin to end, in seconds. A blank field keeps that end."""

    KIND = "labdag.mne.crop"
    data = ld.In(SIGNAL)
    begin = ld.In(ld.Number, None)
    end = ld.In(ld.Number, None)
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is None:
            self.end_request()
            return
        begin = self.data.times[0] if self.begin is None else self.begin
        self.compute(lambda data, end: data.copy().crop(begin, end), self.data, self.end)


class Pick(Plot[Signal], Step):
    """Keeps the channels you list. A blank list keeps every channel."""

    KIND = "labdag.mne.pick"
    data = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is None:
            self.end_request()
            return
        names = chosen(self, self.data)
        self.compute(lambda data: data.copy().pick(names) if names else data, self.data)


class Montage(Plot[Signal], Step):
    """Gives each channel the position that a standard cap layout assigns to its name.

    Scalp maps and interpolation need positions. A channel that the layout lacks gets none.
    """

    KIND = "labdag.mne.montage"
    data = ld.In(SIGNAL)
    layout = ld.In(ld.Text, "colin27_1020", choices=tuple(mne.channels.get_builtin_montages()))
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is not None:
            self.compute(
                lambda data, layout: data.copy().set_montage(layout, on_missing="ignore"),
                self.data,
                self.layout,
            )
        else:
            self.end_request()

    def plot(self, value: Signal) -> Figure:
        return value.plot_sensors(show_names=True, show=False)


class BadChannels(Plot[Signal], Step):
    """Marks the channels you list as bad. Interpolate rebuilds each from its neighbors.

    MNE leaves a channel marked bad out of references, component fits, and averages.
    """

    KIND = "labdag.mne.bad_channels"
    data = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    interpolate = ld.In(ld.Bool, default=True)
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is not None:
            # A blank interpolate leaves the bad channels as they are.
            self.compute(partial(self.marked, interpolate=bool(self.interpolate)), self.data, chosen(self, self.data))
        else:
            self.end_request()

    @staticmethod
    def marked(data: Signal, names: list[str], *, interpolate: bool) -> Signal:
        data = data.copy()
        data.info["bads"] += names
        return data.interpolate_bads() if interpolate else data


class Reference(Plot[Signal], Step):
    """References EEG to the mean of the channels you list, or of every channel for a blank list."""

    KIND = "labdag.mne.reference"
    data = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is not None:
            names = chosen(self, self.data) or "average"
            self.compute(lambda data: data.copy().set_eeg_reference(names), self.data)
        else:
            self.end_request()


class ICA(Plot[mne.io.BaseRaw | mne.BaseEpochs], Step):
    """Splits the signal into independent components and removes the ones you list.

    The figure maps each component on the scalp, or traces each one if the channels have no
    positions. List the numbers of the blink and heartbeat components under exclude. The fit runs
    in the background, and the figure stays blank until it finishes. Filter out the drift below
    1 Hz first.
    """

    KIND = "labdag.mne.ica"
    data = ld.In(RecordingType | EpochsType)
    components = ld.In(ld.Number, 15, is_required=True)
    exclude = ld.Stack(component=ld.In(ld.Number, None))
    out = ld.Out(ld.Any, like="data")

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        # The data and the component count of the latest request for a fit.
        self.job = None
        # The fit of that job, once the worker thread finishes it.
        self.fit = None

    def update(self, ports: set[str]):
        if self.data is None:
            self.job = self.fit = None
            self.end_request()
            return
        if self.job is None or ports & {"data", "components"}:
            self.job = job = self.data, int(self.components)
            self.fit = self.out = None
            fit = mne.preprocessing.ICA(job[1], random_state=0).fit
            self.compute(fit, job[0], done=self.fitted)
        if self.fit is not None:
            self.fit.exclude = [int(number) for row in self.exclude if isinstance(number := row.component, int | float)]
            self.compute(lambda fit, data: fit.apply(data.copy()), self.fit, self.data)

    def fitted(self, fit: mne.preprocessing.ICA):
        self.fit = fit
        self.touch()

    def stop(self):
        # A fit that the pause interrupts starts again at the next play.
        if self.job is not None and self.fit is None:
            self.job = None
        super().stop()

    def plot(self, value: mne.io.BaseRaw | mne.BaseEpochs) -> Figure:
        # The worker can reach a plot after new data discards the fit.
        fit = self.fit
        if fit is None:
            raise ValueError("The components are not ready.")
        if value.get_montage() is None:
            return fit.plot_sources(value, show=False, show_scrollbars=False)
        rows = -(-fit.n_components_ // 5)
        return fit.plot_components(nrows=rows, ncols=5, show=False)


def events_of(recording: mne.io.BaseRaw) -> tuple[np.ndarray, dict[str, int]]:
    """Reads events from annotations, or from the trigger channel of a recording without any."""
    if len(recording.annotations):
        return mne.events_from_annotations(recording)
    events = mne.find_events(recording)
    return events, {str(code): code for code in np.unique(events[:, 2])}


class Events(TablePreview):
    """Lists the time in seconds and the label of each event in a recording."""

    KIND = "labdag.mne.events"
    recording = ld.In(RecordingType)
    out = ld.Out(TableType)

    def update(self, _ports: set[str]):
        raw = self.recording
        if raw is None:
            return
        events, codes = events_of(raw)
        labels = {code: label for label, code in codes.items()}
        times = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
        self.out = Table({"time": times, "label": [labels[code] for code in events[:, 2]]})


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
            events, codes = events_of(raw)
        else:
            labels = [str(label) for label in self.events["label"]]
            codes = {label: code for code, label in enumerate(dict.fromkeys(labels), 1)}
            samples = raw.first_samp + raw.time_as_index(self.events["time"], use_rounding=True)
            events = np.column_stack([samples, np.zeros_like(samples), [codes[label] for label in labels]])
        self.compute(
            partial(
                mne.Epochs,
                baseline=(None, 0) if self.baseline else None,
                reject=None if self.reject is None else {"eeg": self.reject * 1e-6},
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
    """Subtracts response b from response a."""

    KIND = "labdag.mne.contrast"
    a = ld.In(EvokedType, is_required=True)
    b = ld.In(EvokedType, is_required=True)
    out = ld.Out(EvokedType)

    def update(self, _ports: set[str]):
        self.out = mne.combine_evoked([self.a, self.b], [1, -1])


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
        times = [row.time for row in self.times if row.time is not None]
        self.compute(picture, partial(self.evoked.plot_topomap, times or "auto", show=False))


class Spectrum(Plot[mne.time_frequency.Spectrum], Step):
    """Estimates the power of each channel at each frequency from low to high.

    Power is in microvolts squared per hertz for EEG. Epochs give the mean over trials.
    """

    KIND = "labdag.mne.spectrum"
    data = ld.In(SIGNAL)
    low = ld.In(ld.Number, 1, is_required=True)
    high = ld.In(ld.Number, 40, is_required=True)
    frequencies = ld.Out(ld.Array)
    power = ld.Out(ld.Array)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.spectrum: mne.time_frequency.Spectrum | None = None

    def update(self, _ports: set[str]):
        if self.data is not None:
            self.compute(self.estimated, self.data, self.low, self.high)
        else:
            self.end_request()

    @staticmethod
    def estimated(data: Signal, low: float, high: float) -> mne.time_frequency.Spectrum:
        if isinstance(data, mne.BaseEpochs):
            return data.compute_psd(fmin=low, fmax=high).average()
        return data.compute_psd(fmin=low, fmax=high)

    def send(self, result: object):
        # A failed estimate sends None.
        spectrum = result if isinstance(result, mne.time_frequency.Spectrum) else None
        self.spectrum = spectrum
        if spectrum is None:
            self.frequencies = self.power = None
        else:
            power = spectrum.get_data() * scale(spectrum) ** 2
            self.frequencies, self.power = spectrum.freqs, power

    def plotted(self) -> mne.time_frequency.Spectrum | None:
        return self.spectrum

    def plot(self, value: mne.time_frequency.Spectrum) -> Figure:
        return value.plot(show=False)


class Samples(Step):
    """Sends the samples of one channel, or of every channel for a blank choice.

    Time is in seconds. Samples are in microvolts for EEG and in femtoteslas for MEG.
    """

    KIND = "labdag.mne.samples"
    data = ld.In(SIGNAL)
    channel = Name()
    time = ld.Out(ld.Array)
    samples = ld.Out(ld.Array)

    def update(self, _ports: set[str]):
        if self.data is None:
            self.end_request()
            return
        offer(self, "channel", self.data.ch_names)
        self.compute(self.scaled, self.data, self.channel or None)

    @staticmethod
    def scaled(data: Signal, picks: str | None) -> tuple[np.ndarray, np.ndarray]:
        return data.times, np.squeeze(data.get_data(picks) * scale(data, picks))

    def send(self, result: object):
        # A failed read sends None.
        self.time, self.samples = result if isinstance(result, tuple) else (None, None)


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
        samples = (window.get_data(picks) * scale(window, picks)).mean(axis=0)
        at = np.abs(samples).argmax()
        self.mean, self.peak, self.latency = samples.mean(), samples[at], window.times[at]


class Save(ld.Node):
    """Writes a recording, epochs, or a response to a FIF file each time save fires.

    A worker thread writes the file. A pause waits until each file holds the data of its
    latest save.
    """

    KIND = "labdag.mne.save"
    data = ld.In(SIGNAL)
    path = ld.In(ld.Path)
    save = ld.In(ld.Trigger)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.saves = SaveQueue(self)

    def update(self, ports: set[str]):
        if "save" not in ports or self.data is None:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        self.saves.add(self.path, partial(self.data.save, self.path, overwrite=True))

    def stop(self):
        self.saves.finish()
