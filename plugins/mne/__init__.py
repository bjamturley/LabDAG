"""Read, clean, epoch, and average EEG and MEG recordings with MNE-Python.

Ports take seconds, hertz, and microvolts. Wires carry MNE's own objects, and each node shows
MNE's plot of the value it sends. Install with 'uv sync --extra mne'.
"""

import copy
import threading
from functools import partial

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import labdag as ld
import mne
from labdag.graph import VALUE_TYPES
from labdag.images import Image, ImagePreview, ImageType
from labdag.tables import Name, Table, TablePreview, TableType

matplotlib.use("Agg")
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
VALUE_TYPES.update(
    {mne.io.BaseRaw: RecordingType, mne.BaseEpochs: EpochsType, mne.Evoked: EvokedType}
)
SIGNAL = RecordingType | EpochsType | EvokedType

# The factor that turns the SI unit of each kind of channel into microvolts, femtoteslas, or
# femtoteslas per centimeter.
SCALE = {"eeg": 1e6, "eog": 1e6, "ecg": 1e6, "emg": 1e6, "mag": 1e15, "grad": 1e13}


def scale(data, picks=None):
    """Lists the factor of each picked channel as a column."""
    return np.array([SCALE.get(kind, 1.0) for kind in data.get_channel_types(picks)])[:, None]


def picture(drawn, frame=None):
    """Renders a matplotlib figure as an image and closes the figure.

    Given the widget that shows the image, stretches the figure to the shape of the widget.
    """
    if frame is not None:
        drawn.set_size_inches(4.8, 4.8 * frame.height() / frame.width())
    drawn.canvas.draw()
    image = Image.from_array(np.asarray(drawn.canvas.buffer_rgba()))
    plt.close(drawn)
    return image


class Plot(ImagePreview):
    """Shows MNE's plot of the value on `out`."""

    def plot(self, value):
        if isinstance(value, mne.Evoked):
            return value.plot(show=False)
        return value.plot(show=False, show_scrollbars=False)

    def draw(self, figure):
        value = self.sent.get("out")
        figure.set_image(None if value is None else picture(self.plot(value), figure))


class Choices:
    """Gives a node its own copy of each dropdown, to fill with names from its data."""

    def __init__(self, graph):
        super().__init__(graph)
        for name, port in self.inputs.items():
            if isinstance(port, Name):
                self.inputs[name] = copy.copy(port)

    def offer(self, port, names):
        """Lists names in a dropdown, after a blank choice."""
        choices = ("", *names)
        if self.inputs[port].choices != choices:
            self.inputs[port].choices = choices
            self.graph.changed(self, port)


def chosen(node):
    """Offers the channels of the data in each row of `channels` and lists the names chosen."""
    for row in node.channels:
        node.offer(f"{row.prefix}.name", node.data.ch_names)
    return [row.name for row in node.channels if row.name]


class Recording(Plot, ld.Node):
    """Reads a recording in any format that MNE knows by its file name."""

    path = ld.FileInput(".fif", ".edf", ".bdf", ".gdf", ".vhdr", ".set", ".cnt")
    out = ld.Out(RecordingType)

    def update(self, ports):
        if self.path:
            self.out = mne.io.read_raw(self.path, preload=True)
        elif self.sent:
            self.out = None


class Filter(Plot, ld.Node):
    """Keeps the frequencies from low to high and removes the notch frequency with its harmonics.

    Leave a field blank to skip that part.
    """

    data = ld.In(RecordingType)
    low = ld.In(ld.Number, None)
    high = ld.In(ld.Number, None)
    notch = ld.In(ld.Number, None)
    out = ld.Out(RecordingType, like="data")

    def update(self, ports):
        if self.data is None:
            return
        data = self.data.copy()
        if self.low is not None or self.high is not None:
            data.filter(self.low, self.high)
        if self.notch is not None:
            data.notch_filter(np.arange(self.notch, data.info["sfreq"] / 2, self.notch))
        self.out = data


class Resample(Plot, ld.Node):
    """Changes the sampling rate to a number of samples per second."""

    data = ld.In(SIGNAL)
    rate = ld.In(ld.Number, 250)
    out = ld.Out(ld.Any, like="data")

    def update(self, ports):
        if self.data is not None:
            self.out = self.data.copy().resample(self.rate)


class Crop(Plot, ld.Node):
    """Keeps the samples from begin to end, in seconds. A blank field keeps that end."""

    data = ld.In(SIGNAL)
    begin = ld.In(ld.Number, None)
    end = ld.In(ld.Number, None)
    out = ld.Out(ld.Any, like="data")

    def update(self, ports):
        if self.data is None:
            return
        begin = self.data.times[0] if self.begin is None else self.begin
        self.out = self.data.copy().crop(begin, self.end)


class Pick(Choices, Plot, ld.Node):
    """Keeps the channels you list. A blank list keeps every channel."""

    data = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    out = ld.Out(ld.Any, like="data")

    def update(self, ports):
        if self.data is None:
            return
        names = chosen(self)
        self.out = self.data.copy().pick(names) if names else self.data


class Montage(Plot, ld.Node):
    """Gives each channel the position that a standard cap layout assigns to its name.

    Scalp maps and interpolation need positions. A channel that the layout lacks gets none.
    """

    data = ld.In(SIGNAL)
    layout = ld.In(ld.Text, "standard_1020", choices=tuple(mne.channels.get_builtin_montages()))
    out = ld.Out(ld.Any, like="data")

    def update(self, ports):
        if self.data is not None:
            self.out = self.data.copy().set_montage(self.layout, on_missing="ignore")

    def plot(self, value):
        return value.plot_sensors(show_names=True, show=False)


class BadChannels(Choices, Plot, ld.Node):
    """Marks the channels you list as bad. Interpolate rebuilds each from its neighbors.

    MNE leaves a channel marked bad out of references, component fits, and averages.
    """

    data = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    interpolate = ld.In(ld.Bool, True)
    out = ld.Out(ld.Any, like="data")

    def update(self, ports):
        if self.data is None:
            return
        data = self.data.copy()
        data.info["bads"] += chosen(self)
        self.out = data.interpolate_bads() if self.interpolate else data


class Reference(Choices, Plot, ld.Node):
    """References EEG to the mean of the channels you list, or of every channel for a blank list."""

    data = ld.In(SIGNAL)
    channels = ld.Stack(name=Name())
    out = ld.Out(ld.Any, like="data")

    def update(self, ports):
        if self.data is not None:
            self.out = self.data.copy().set_eeg_reference(chosen(self) or "average")


class ICA(Plot, ld.Node):
    """Splits the signal into independent components and removes the ones you list.

    The figure maps each component on the scalp, or traces each one if the channels have no
    positions. List the numbers of the blink and heartbeat components under exclude. The fit runs
    in the background, and the figure stays blank until it finishes. Filter out the drift below
    1 Hz first.
    """

    data = ld.In(RecordingType | EpochsType)
    components = ld.In(ld.Number, 15)
    exclude = ld.Stack(component=ld.In(ld.Number, None))
    out = ld.Out(ld.Any, like="data")
    # The data and the component count of the latest request for a fit.
    job = None
    # The fit of that job, once a worker thread finishes it.
    fit = None
    busy = False

    def update(self, ports):
        if self.data is None:
            return
        if self.job is None or ports & {"data", "components"}:
            self.job, self.fit, self.out = (self.data, int(self.components)), None, None
            if not self.busy:
                self.work()
        if self.fit is not None:
            rows = [row.component for row in self.exclude]
            self.fit.exclude = [int(number) for number in rows if number is not None]
            self.out = self.fit.apply(self.data.copy())

    def work(self):
        """Fits the latest job on a worker thread, which hands the result to the graph."""
        job = self.job

        def run():
            try:
                result = mne.preprocessing.ICA(job[1], random_state=0).fit(job[0])
            except Exception as error:
                result = error
            self.graph.queue(partial(self.graph.call, self.receive, job, result), self)

        self.busy = True
        threading.Thread(target=run, name="ICA", daemon=True).start()

    def receive(self, job, result):
        self.busy = False
        if job is not self.job:
            self.work()
        elif isinstance(result, Exception):
            raise result
        else:
            self.fit = result
            self.graph.touch(self)

    def plot(self, value):
        if value.get_montage() is None:
            return self.fit.plot_sources(value, show=False, show_scrollbars=False)
        rows = -(-self.fit.n_components_ // 5)
        return self.fit.plot_components(nrows=rows, ncols=5, show=False)


def events_of(recording):
    """Reads events from annotations, or from the trigger channel of a recording without any."""
    if len(recording.annotations):
        return mne.events_from_annotations(recording)
    events = mne.find_events(recording)
    return events, {str(code): code for code in np.unique(events[:, 2])}


class Events(TablePreview, ld.Node):
    """Lists the time in seconds and the label of each event in a recording."""

    recording = ld.In(RecordingType)
    out = ld.Out(TableType)

    def update(self, ports):
        raw = self.recording
        if raw is None:
            return
        events, codes = events_of(raw)
        labels = {code: label for label, code in codes.items()}
        times = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
        self.out = Table({"time": times, "label": [labels[code] for code in events[:, 2]]})


class Epoch(Plot, ld.Node):
    """Cuts a trial from `before` seconds ahead of each event to `after` seconds past it.

    Uses the events of the recording unless a table with a time and a label column arrives on
    events. Baseline subtracts the mean of the samples before the event. Reject drops each trial
    whose EEG swings by more than that many microvolts.
    """

    recording = ld.In(RecordingType)
    events = ld.In(TableType)
    before = ld.In(ld.Number, 0.2)
    after = ld.In(ld.Number, 0.5)
    baseline = ld.In(ld.Bool, True)
    reject = ld.In(ld.Number, None)
    out = ld.Out(EpochsType)

    def update(self, ports):
        raw = self.recording
        if raw is None:
            return
        if self.events is None:
            events, codes = events_of(raw)
        else:
            labels = [str(label) for label in self.events["label"]]
            codes = {label: code for code, label in enumerate(dict.fromkeys(labels), 1)}
            samples = raw.first_samp + raw.time_as_index(self.events["time"], use_rounding=True)
            events = np.column_stack(
                [samples, np.zeros_like(samples), [codes[label] for label in labels]]
            )
        self.out = mne.Epochs(
            raw,
            events,
            codes,
            -self.before,
            self.after,
            baseline=(None, 0) if self.baseline else None,
            reject=None if self.reject is None else {"eeg": self.reject * 1e-6},
            preload=True,
        )


class Average(Choices, Plot, ld.Node):
    """Averages the trials of one condition, or every trial for a blank choice."""

    epochs = ld.In(EpochsType)
    condition = Name()
    out = ld.Out(EvokedType)

    def update(self, ports):
        if self.epochs is None:
            return
        self.offer("condition", self.epochs.event_id)
        self.out = (self.epochs[self.condition] if self.condition else self.epochs).average()


class Contrast(Plot, ld.Node):
    """Subtracts response b from response a."""

    a = ld.In(EvokedType)
    b = ld.In(EvokedType)
    out = ld.Out(EvokedType)

    def update(self, ports):
        if self.a is not None and self.b is not None:
            self.out = mne.combine_evoked([self.a, self.b], [1, -1])


class Topomap(ImagePreview, ld.Node):
    """Maps a response on the scalp at each time you list, in seconds.

    For a blank list, MNE spreads the maps over the response.
    """

    evoked = ld.In(EvokedType)
    times = ld.Stack(time=ld.In(ld.Number, None))
    out = ld.Out(ImageType)

    def update(self, ports):
        if self.evoked is None:
            return
        times = [row.time for row in self.times if row.time is not None]
        self.out = picture(self.evoked.plot_topomap(times or "auto", show=False))


class Spectrum(ImagePreview, ld.Node):
    """Estimates the power of each channel at each frequency from low to high.

    Power is in microvolts squared per hertz for EEG. Epochs give the mean over trials.
    """

    data = ld.In(SIGNAL)
    low = ld.In(ld.Number, 1)
    high = ld.In(ld.Number, 40)
    frequencies = ld.Out(ld.Array)
    power = ld.Out(ld.Array)
    spectrum = None

    def update(self, ports):
        if self.data is None:
            return
        spectrum = self.data.compute_psd(fmin=self.low, fmax=self.high)
        if isinstance(self.data, mne.BaseEpochs):
            spectrum = spectrum.average()
        self.spectrum = spectrum
        self.frequencies = spectrum.freqs
        self.power = spectrum.get_data() * scale(spectrum) ** 2

    def draw(self, figure):
        spectrum = self.spectrum
        figure.set_image(None if spectrum is None else picture(spectrum.plot(show=False), figure))


class Samples(Choices, ld.Node):
    """Sends the samples of one channel, or of every channel for a blank choice.

    Time is in seconds. Samples are in microvolts for EEG and in femtoteslas for MEG.
    """

    data = ld.In(SIGNAL)
    channel = Name()
    time = ld.Out(ld.Array)
    samples = ld.Out(ld.Array)

    def update(self, ports):
        if self.data is None:
            return
        self.offer("channel", self.data.ch_names)
        picks = self.channel or None
        self.time = self.data.times
        self.samples = np.squeeze(self.data.get_data(picks) * scale(self.data, picks))


class Measure(Choices, ld.Node):
    """Measures a response between begin and end, in seconds.

    Takes one channel, or the mean of every channel for a blank choice. The peak is the sample
    farthest from zero, and latency is its time.
    """

    evoked = ld.In(EvokedType)
    channel = Name()
    begin = ld.In(ld.Number, 0.0)
    end = ld.In(ld.Number, 0.5)
    mean = ld.Out(ld.Number)
    peak = ld.Out(ld.Number)
    latency = ld.Out(ld.Number)

    def update(self, ports):
        if self.evoked is None:
            return
        self.offer("channel", self.evoked.ch_names)
        picks = self.channel or None
        window = self.evoked.copy().crop(self.begin, self.end)
        samples = (window.get_data(picks) * scale(window, picks)).mean(axis=0)
        at = np.abs(samples).argmax()
        self.mean, self.peak, self.latency = samples.mean(), samples[at], window.times[at]


class Save(ld.Node):
    """Writes a recording, epochs, or a response to a FIF file each time save fires."""

    data = ld.In(SIGNAL)
    path = ld.In(ld.Path)
    save = ld.In(ld.Trigger)

    def update(self, ports):
        if "save" not in ports or self.data is None:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        self.data.save(self.path, overwrite=True)
