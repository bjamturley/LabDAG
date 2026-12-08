"""Read, clean, epoch, and average EEG and MEG recordings with MNE-Python.

Ports take seconds, hertz, and microvolts. Wires carry MNE's own objects, and each node shows
MNE's plot of the value it sends. Work that takes long on a long recording runs on worker
threads, and a figure keeps its plot until the next one is ready. Install with
'uv sync --extra mne'.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from functools import partial
from queue import SimpleQueue

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import labdag as ld
import mne
from labdag.media.images import Image, ImagePreview, ImageType, ImageView
from labdag.tables import Name, Table, TablePreview, TableType

MENU = "MNE"
mpl.use("Agg")
mne.set_log_level("ERROR")
mne.viz.set_browser_backend("matplotlib")

RecordingType = ld.DataType("Recording", color="#5c8fd6")
EpochsType = ld.DataType(
    "Epochs",
    color="#d6a05c",
    load_file=mne.read_epochs,
    file_filter="Epochs (*epo.fif *epo.fif.gz);;All files (*)",
)
EvokedType = ld.DataType(
    "Evoked",
    color="#c36bd1",
    load_file=lambda path: mne.read_evokeds(path)[0],
    file_filter="Evoked (*ave.fif *ave.fif.gz);;All files (*)",
)
ld.register_python_type(mne.io.BaseRaw, RecordingType)
ld.register_python_type(mne.BaseEpochs, EpochsType)
ld.register_python_type(mne.Evoked, EvokedType)
SIGNAL = RecordingType | EpochsType | EvokedType

# The factor that turns the SI unit of each kind of channel into microvolts, femtoteslas, or
# femtoteslas per centimeter.
SCALE = {"eeg": 1e6, "eog": 1e6, "ecg": 1e6, "emg": 1e6, "mag": 1e15, "grad": 1e13}


def scale(data: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked | mne.time_frequency.Spectrum, picks: str | None = None):
    """Lists the factor of each picked channel as a column."""
    return np.array([SCALE.get(kind, 1.0) for kind in data.get_channel_types(picks)])[:, None]


# Held by the thread that draws a plot, as pyplot keeps one state for every thread.
PYPLOT = threading.Lock()
# The plots that the figures wait for.
PLOTS = SimpleQueue()


def draw_plots():
    while True:
        try:
            PLOTS.get()()
        except Exception:
            logging.getLogger(__name__).exception("MNE plot worker failed")


threading.Thread(target=draw_plots, daemon=True, name="MNE plots").start()


def picture(plot: Callable, shape: tuple[int, int] | None = None):
    """Renders the matplotlib figure that `plot()` draws as an image, and closes the figure.

    Given the width and the height of the widget that shows the image, stretches the figure
    to that shape.
    """
    with PYPLOT:
        drawn = plot()
        try:
            if shape is not None:
                drawn.set_size_inches(4.8, 4.8 * shape[1] / shape[0])
            drawn.canvas.draw()
            return Image.from_array(np.asarray(drawn.canvas.buffer_rgba()))
        finally:
            plt.close(drawn)


class Plot(ImagePreview):
    """Shows MNE's plot of the value on `out`.

    A worker thread draws the plot, and the figure keeps its plot until the next one is ready.
    """

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        # The value and the shape of the plot that the figure asked for last.
        self.asked = None
        # The newest plot.
        self.image = None
        self.rendering = False
        self.plot_error = None

    def plotted(self):
        """Gives the value that the figure shows."""
        return self.out

    def plot(self, value: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked):
        if isinstance(value, mne.Evoked):
            return value.plot(show=False)
        return value.plot(show=False, show_scrollbars=False)

    def draw(self, figure: ImageView):
        value, shape = self.plotted(), (figure.width(), figure.height())
        if value is None:
            self.asked = self.image = self.plot_error = None
        elif self.asked is None or self.asked[0] is not value or self.asked[1] != shape:
            self.asked = value, shape
            if not self.rendering:
                self.rendering = True
                PLOTS.put(self.render)
        figure.set_image(self.image)
        if self.plot_error is not None:
            raise ValueError(self.plot_error)

    def render(self):
        """Takes the newest request when the worker reaches this node."""
        if self.graph.is_closed:
            return
        request = self.asked
        image = message = None
        try:
            if request is not None:
                image = picture(partial(self.plot, request[0]), request[1])
        except Exception as error:  # noqa: BLE001 - Report backend failures to the graph thread.
            message = str(error) or type(error).__name__
        self.graph.queue(partial(self.show, request, image, message), self)

    def show(self, request: tuple[object, tuple[int, int]] | None, image: Image | None, message: str | None):
        if request is self.asked:
            self.plot_error = message
            if message is None:
                self.image = image
        elif self.asked is not None:
            PLOTS.put(self.render)
            return
        self.rendering = False
        self.graph.updated(self)


class Step:
    """Does its work on a worker thread, as the work takes long on a long recording."""

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        # The token of the newest call of `compute`.
        self.request = None

    def compute(self, work: Callable, *inputs: object, done: Callable | None = None):
        """Completes this update on the graph thread before downstream nodes run."""
        self.request = request = object()
        self.graph.wait_for_update(self, is_waiting=True)

        def receive(result: object) -> None:
            (done or self.send)(result)
            self.end_request()

        self.background(
            partial(work, *inputs),
            receive,
            should_keep_latest=True,
            active=lambda: self.request is request,
            on_error=self.fail_request,
        )

    def fail_request(self):
        try:
            self.send(None)
        finally:
            self.end_request()

    def end_request(self):
        """Releases downstream nodes and discards later results for this request."""
        self.request = None
        self.graph.wait_for_update(self, is_waiting=False)

    def stop(self):
        if self.request is not None:
            self.end_request()
            self.touch()

    def send(self, result: object):
        self.out = result


def offer(node: ld.Node, port: str, names: list[str]):
    """Lists names in a dropdown of a node, after a blank choice."""
    node.set_choices(port, ("", *names))


def chosen(node: ld.Node):
    """Offers the channels of the data in each row of `channels` and lists the names chosen."""
    for row in node.channels:
        offer(node, row.port("name"), node.data.ch_names)
    return [row.name for row in node.channels if row.name]


class Recording(Plot, Step, ld.Node):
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


class Filter(Plot, Step, ld.Node):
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
    def filtered(
        data: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked, low: float | None, high: int | None, notch: float | None
    ) -> mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked:
        data = data.copy()
        if low is not None or high is not None:
            data.filter(low, high)
        if notch is not None:
            data.notch_filter(np.arange(notch, data.info["sfreq"] / 2, notch))
        return data


class Resample(Plot, Step, ld.Node):
    """Changes the sampling rate to a number of samples per second."""

    KIND = "labdag.mne.resample"
    data = ld.In(SIGNAL)
    rate = ld.In(ld.Number, 250)
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is not None:
            self.compute(lambda data, rate: data.copy().resample(rate), self.data, self.rate)
        else:
            self.end_request()


class Crop(Plot, Step, ld.Node):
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


class Pick(Plot, Step, ld.Node):
    """Keeps the channels you list. A blank list keeps every channel."""

    KIND = "labdag.mne.pick"
    data = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is None:
            self.end_request()
            return
        names = chosen(self)
        self.compute(lambda data: data.copy().pick(names) if names else data, self.data)


class Montage(Plot, Step, ld.Node):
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

    def plot(self, value: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked):
        return value.plot_sensors(show_names=True, show=False)


class BadChannels(Plot, Step, ld.Node):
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
            self.compute(partial(self.marked, interpolate=self.interpolate), self.data, chosen(self))
        else:
            self.end_request()

    @staticmethod
    def marked(
        data: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked, names: list[str], *, interpolate: bool
    ) -> mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked:
        data = data.copy()
        data.info["bads"] += names
        return data.interpolate_bads() if interpolate else data


class Reference(Plot, Step, ld.Node):
    """References EEG to the mean of the channels you list, or of every channel for a blank list."""

    KIND = "labdag.mne.reference"
    data = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    out = ld.Out(ld.Any, like="data")

    def update(self, _ports: set[str]):
        if self.data is not None:
            names = chosen(self) or "average"
            self.compute(lambda data: data.copy().set_eeg_reference(names), self.data)
        else:
            self.end_request()


class ICA(Plot, Step, ld.Node):
    """Splits the signal into independent components and removes the ones you list.

    The figure maps each component on the scalp, or traces each one if the channels have no
    positions. List the numbers of the blink and heartbeat components under exclude. The fit runs
    in the background, and the figure stays blank until it finishes. Filter out the drift below
    1 Hz first.
    """

    KIND = "labdag.mne.ica"
    data = ld.In(RecordingType | EpochsType)
    components = ld.In(ld.Number, 15)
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
            rows = [row.component for row in self.exclude]
            self.fit.exclude = [int(number) for number in rows if number is not None]
            self.compute(lambda fit, data: fit.apply(data.copy()), self.fit, self.data)

    def fitted(self, fit: mne.preprocessing.ICA):
        self.fit = fit
        self.touch()

    def stop(self):
        # A fit that the pause interrupts starts again at the next play.
        if self.job is not None and self.fit is None:
            self.job = None
        super().stop()

    def plot(self, value: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked):
        if value.get_montage() is None:
            return self.fit.plot_sources(value, show=False, show_scrollbars=False)
        rows = -(-self.fit.n_components_ // 5)
        return self.fit.plot_components(nrows=rows, ncols=5, show=False)


def events_of(recording: mne.io.BaseRaw):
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


class Epoch(Plot, Step, ld.Node):
    """Cuts a trial from `before` seconds ahead of each event to `after` seconds past it.

    Uses the events of the recording unless a table with a time and a label column arrives on
    events. Baseline subtracts the mean of the samples before the event. Reject drops each trial
    whose EEG swings by more than that many microvolts.
    """

    KIND = "labdag.mne.epoch"
    recording = ld.In(RecordingType)
    events = ld.In(TableType)
    before = ld.In(ld.Number, 0.2)
    after = ld.In(ld.Number, 0.5)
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


class Average(Plot, ld.Node):
    """Averages the trials of one condition, or every trial for a blank choice."""

    KIND = "labdag.mne.average"
    epochs = ld.In(EpochsType, is_required=True)
    condition = Name()
    out = ld.Out(EvokedType)

    def update(self, _ports: set[str]):
        offer(self, "condition", self.epochs.event_id)
        self.out = (self.epochs[self.condition] if self.condition else self.epochs).average()


class Contrast(Plot, ld.Node):
    """Subtracts response b from response a."""

    KIND = "labdag.mne.contrast"
    a = ld.In(EvokedType, is_required=True)
    b = ld.In(EvokedType, is_required=True)
    out = ld.Out(EvokedType)

    def update(self, _ports: set[str]):
        self.out = mne.combine_evoked([self.a, self.b], [1, -1])


class Topomap(ImagePreview, Step, ld.Node):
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


class Spectrum(Plot, Step, ld.Node):
    """Estimates the power of each channel at each frequency from low to high.

    Power is in microvolts squared per hertz for EEG. Epochs give the mean over trials.
    """

    KIND = "labdag.mne.spectrum"
    data = ld.In(SIGNAL)
    low = ld.In(ld.Number, 1)
    high = ld.In(ld.Number, 40)
    frequencies = ld.Out(ld.Array)
    power = ld.Out(ld.Array)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.spectrum = None

    def update(self, _ports: set[str]):
        if self.data is not None:
            self.compute(self.estimated, self.data, self.low, self.high)
        else:
            self.end_request()

    @staticmethod
    def estimated(
        data: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked, low: float, high: float
    ) -> mne.time_frequency.Spectrum:
        spectrum = data.compute_psd(fmin=low, fmax=high)
        return spectrum.average() if isinstance(data, mne.BaseEpochs) else spectrum

    def send(self, spectrum: mne.time_frequency.Spectrum):
        self.spectrum = spectrum
        if spectrum is None:
            self.frequencies = self.power = None
        else:
            power = spectrum.get_data() * scale(spectrum) ** 2
            self.frequencies, self.power = spectrum.freqs, power

    def plotted(self):
        return self.spectrum

    def plot(self, value: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked):
        return value.plot(show=False)


class Samples(Step, ld.Node):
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
    def scaled(data: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked, picks: str | None) -> tuple[np.ndarray, np.ndarray]:
        return data.times, np.squeeze(data.get_data(picks) * scale(data, picks))

    def send(self, result: object):
        self.time, self.samples = result if result is not None else (None, None)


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
    """Writes a recording, epochs, or a response to a FIF file each time save fires."""

    KIND = "labdag.mne.save"
    data = ld.In(SIGNAL)
    path = ld.In(ld.Path)
    save = ld.In(ld.Trigger)

    def update(self, ports: set[str]):
        if "save" not in ports or self.data is None:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        self.data.save(self.path, overwrite=True)
