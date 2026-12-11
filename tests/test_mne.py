from __future__ import annotations

import json
import pathlib
import threading
import time
import weakref
from collections.abc import Callable, Generator
from functools import partial
from itertools import pairwise
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6.QtCore import QCoreApplication, QEvent

import labdag as ld
from labdag.graph import Graph
from labdag.media.images import Image
from labdag.node import Node
from labdag.plugins.default.functions.arrays import Iterator
from labdag.plugins.default.objects import List
from labdag.tables import Table
from labdag.ui.scene import Scene

mne = pytest.importorskip("mne")
import labdag.plugins.mne as plugin  # noqa: E402 - The plugin imports MNE, so the module skips first without it.
from labdag.plugins.mne import _plots  # noqa: E402 - The plugin imports MNE, so the module skips first without it.

RATE = 250


def make_recording(seed: int = 0) -> mne.io.RawArray:
    """Builds a minute of 32-channel EEG with a 6 uV response to targets and 2 uV to standards.

    Each response peaks 0.4 s after its event.
    """
    names = mne.channels.make_standard_montage("biosemi32").ch_names
    samples = np.random.default_rng(seed).normal(0, 1e-6, (32, 60 * RATE))
    onsets = np.arange(1.0, 59)
    labels = ["target" if i % 4 == 0 else "standard" for i in range(len(onsets))]
    bump = np.hanning(RATE // 5) * 1e-6
    for onset, label in zip(onsets, labels, strict=True):
        start = int((onset + 0.3) * RATE)
        samples[:, start : start + len(bump)] += bump * (6 if label == "target" else 2)
    raw = mne.io.RawArray(samples, mne.create_info(names, RATE, "eeg"))
    raw.set_montage("biosemi32")
    raw.set_annotations(mne.Annotations(onsets, 0, labels))
    return raw


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    folder = tmp_path_factory.mktemp("recordings")
    paths = [str(folder / f"sub-{subject}_raw.fif") for subject in range(3)]
    for subject, path in enumerate(paths):
        make_recording(subject).save(path)
    return paths


@pytest.fixture
def graph() -> Generator[Graph]:
    graph = Graph(failed=pytest.fail)
    yield graph
    graph.pause()


def chain(graph: Graph, *nodes: Node):
    """Wires each `out` to the first input of the next node."""
    for source, target in pairwise(nodes):
        graph.connect(source, "out", target, next(iter(target.inputs)))


def read_collected(node: Node) -> list:
    """Returns the values that a List node collected so far."""
    values = node.sent.get("out", [])
    assert isinstance(values, list)
    return values


def wait_for(graph: Graph, condition: Callable, timeout: int = 30):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "Timed out waiting for the worker thread"
        graph.flush()
        time.sleep(0.002)


def settle(graph: Graph):
    """Runs the graph until the worker threads handed over their results."""
    graph.flush()
    wait_for(graph, lambda: not any(node.background_jobs for node in graph.nodes))


def test_contrast_waits_for_both_crops_from_each_recording(graph: Graph, monkeypatch: pytest.MonkeyPatch):
    class Source(ld.Node):
        out = ld.Out(plugin.EvokedType)

    source, crop, relay = graph.add(Source), graph.add(plugin.Crop), graph.add(plugin.Crop)
    chain(graph, source, crop, relay)
    slow, contrast = graph.add(plugin.Crop), graph.add(plugin.Contrast)
    graph.connect(source, "out", slow, "signal")
    graph.connect(relay, "out", contrast, "first")
    graph.connect(slow, "out", contrast, "second")
    sent = []
    graph.changed = lambda node, port: (
        sent.append(node.sent[port].data[0, 0]) if node is contrast and port == "out" else None
    )
    info = mne.create_info(["Cz"], RATE, "eeg")
    graph.play()
    source.out = mne.EvokedArray(np.ones((1, 10)), info)
    settle(graph)

    gate = threading.Event()
    compute = slow.compute

    def delayed(work: Callable, *args: object):
        def wait() -> object:
            assert gate.wait(5)
            return work(*args)

        compute(wait)

    monkeypatch.setattr(slow, "compute", delayed)
    try:
        source.out = mne.EvokedArray(np.full((1, 10), 2.0), info)

        def is_relayed() -> bool:
            evoked = relay.sent["out"]
            assert isinstance(evoked, mne.Evoked)
            return evoked.data[0, 0] == 2

        wait_for(graph, is_relayed)
        assert sent == [0]
    finally:
        gate.set()
    settle(graph)
    assert sent == [0, 0]


@pytest.mark.parametrize("action", ["resume", "clear", "clear before error"])
def test_first_read_obeys_pause_and_path_changes(graph: Graph, monkeypatch: pytest.MonkeyPatch, action: str):
    entered, release = threading.Event(), threading.Event()
    reads = []
    raw = make_recording()

    def read(path: str, **_options: object) -> mne.io.BaseRaw:
        reads.append(path)
        entered.set()
        assert release.wait(5)
        if action == "clear before error":
            raise ValueError("abandoned read")
        return raw

    monkeypatch.setattr(mne.io, "read_raw", read)
    node = graph.add(plugin.Recording)
    graph.play()
    node.path = "first.fif"
    graph.flush()
    try:
        assert entered.wait(5)
        if action == "resume":
            graph.pause()
            graph.play()
        else:
            node.path = ""
        graph.flush()
    finally:
        release.set()
    settle(graph)
    if action == "resume":
        assert reads == ["first.fif", "first.fif"]
        assert node.sent["out"] is raw
    else:
        assert reads == ["first.fif"]
        assert node.sent.get("out") is None
    assert not graph.copy_failures()
    assert not graph.blocked


def test_failed_read_clears_the_recording_and_releases_downstream_updates(
    graph: Graph, files: list, tmp_path: pathlib.Path
):
    seen = []

    class Observer(ld.Node):
        recording = ld.In(plugin.RecordingType)
        label = ld.In(ld.Text)

        def update(self, _ports: set[str]):
            seen.append((self.recording, self.label))

    errors = []
    graph.failed = errors.append
    read, observer = graph.add(plugin.Recording), graph.add(Observer)
    chain(graph, read, observer)
    read.path = files[0]
    graph.play()
    settle(graph)
    assert read.out is not None
    assert seen[-1][0] is read.out

    read.path = str(tmp_path / "missing_raw.fif")
    settle(graph)
    observer.label = "next trial"
    graph.flush()
    assert len(errors) == 1
    assert "missing_raw.fif" in errors[0]
    assert read.out is None
    assert seen[-1] == (None, "next trial")

    read.path = files[1]
    settle(graph)
    assert read.out is not None
    assert seen[-1] == (read.out, "next trial")


@pytest.mark.usefixtures("app")
def test_plot_queue_releases_old_values_and_survives_scene_disposal(graph: Graph, monkeypatch: pytest.MonkeyPatch):
    scene = Scene({})
    old, current = scene.graph.add(plugin.Recording), graph.add(plugin.Recording)
    old_view, view = old.make_figure(), current.make_figure()
    entered, release = threading.Event(), threading.Event()
    seen = []
    image = Image.from_array(np.zeros((2, 2, 3), dtype=np.uint8))

    def render_image(plot: partial, _shape: tuple) -> Image:
        seen.append(plot.args[0])
        if len(seen) == 1:
            entered.set()
            assert release.wait(5)
        return image

    monkeypatch.setattr(_plots, "render_image", render_image)
    old.sent["out"] = object()
    old.draw(old_view)
    try:
        assert entered.wait(5)
        current.sent["out"] = np.arange(4)
        obsolete = weakref.ref(current.sent["out"])
        current.draw(view)
        current.sent["out"] = object()
        current.draw(view)
        assert obsolete() is None
        scene.deleteLater()
        QCoreApplication.sendPostedEvents(scene, QEvent.Type.DeferredDelete)
        assert scene.graph.is_closed
    finally:
        release.set()
    wait_for(graph, lambda: current.image is image)
    assert seen == [old.sent["out"], current.sent["out"]]


@pytest.mark.usefixtures("app")
def test_failed_plot_marks_its_node_until_a_new_plot_succeeds(graph: Graph, monkeypatch: pytest.MonkeyPatch):
    errors = []
    graph.failed = errors.append
    node = graph.add(plugin.Montage)
    view = node.make_figure()
    graph.updated = lambda updated: graph.call(updated.draw, view)
    image = Image.from_array(np.zeros((2, 2, 3), dtype=np.uint8))
    render_image = Mock(side_effect=[image, ValueError("missing positions"), image])
    monkeypatch.setattr(_plots, "render_image", render_image)
    for count in range(1, 4):
        node.sent["out"] = object()
        graph.call(node.draw, view)
        wait_for(graph, lambda: not node.is_rendering)
        assert view.image is image
        assert ((node, "draw") in graph.copy_failures()) == (count == 2)
    assert errors == ["Montage: missing positions"]


def test_erp_flows_along_data_wires_and_survives_a_save(graph: Graph, files: list):
    load, filt, epoch, target = (
        graph.add(plugin.Recording),
        graph.add(plugin.Filter),
        graph.add(plugin.Epoch),
        graph.add(plugin.Average),
    )
    chain(graph, load, filt, epoch, target)
    standard, contrast, measure = graph.add(plugin.Average), graph.add(plugin.Contrast), graph.add(plugin.Measure)
    graph.connect(epoch, "out", standard, "epochs")
    graph.connect(target, "out", contrast, "first")
    graph.connect(standard, "out", contrast, "second")
    graph.connect(contrast, "out", measure, "evoked")
    load.path = files[0]
    filt.low, filt.high = 0.5, 30
    target.condition, standard.condition, measure.channel = "target", "standard", "Cz"
    graph.play()
    settle(graph)

    assert all(node.inputs[port].type != ld.Trigger for *_, node, port in graph.wires)
    assert target.inputs["condition"].choices == ("", "standard", "target")
    channels = measure.inputs["channel"].choices
    assert isinstance(channels, tuple)
    assert channels[:3] == ("", "Fp1", "AF3")
    targets, standards = target.sent["out"], standard.sent["out"]
    assert isinstance(targets, mne.Evoked)
    assert isinstance(standards, mne.Evoked)
    assert targets.nave == 15
    assert standards.nave == 43
    assert measure.sent["peak"] == pytest.approx(4, abs=0.6)
    assert measure.sent["latency"] == pytest.approx(0.4, abs=0.03)

    wide = measure.sent["mean"]
    assert isinstance(wide, float)
    measure.begin, measure.end = 0.35, 0.45
    graph.flush()
    narrow = measure.sent["mean"]
    assert isinstance(narrow, float)
    assert narrow > 2 * wide
    peak = measure.sent["peak"]
    assert isinstance(peak, float)
    filt.high = 3
    settle(graph)
    filtered = measure.sent["peak"]
    assert isinstance(filtered, float)
    assert filtered < 0.8 * peak

    saved = json.loads(json.dumps(graph.dump()))
    restored = Graph(failed=pytest.fail)
    nodes = restored.load(
        saved, [plugin.Recording, plugin.Filter, plugin.Epoch, plugin.Average, plugin.Contrast, plugin.Measure]
    )
    restored.play()
    settle(restored)
    assert nodes[-1].sent["peak"] == measure.sent["peak"]
    restored.pause()


def test_cleaning_nodes_pass_on_the_type_they_receive(graph: Graph):
    load, pick, epoch, reference = (
        graph.add(plugin.Recording),
        graph.add(plugin.Pick),
        graph.add(plugin.Epoch),
        graph.add(plugin.Reference),
    )
    chain(graph, load, pick, epoch, reference)
    contrast, filt = graph.add(plugin.Contrast), graph.add(plugin.Filter)
    assert graph.resolve(pick, "out") == plugin.RecordingType
    assert graph.resolve(reference, "out") == plugin.EpochsType
    with pytest.raises(ValueError, match="Recording -> Evoked input mismatch"):
        graph.connect(pick, "out", contrast, "first")
    with pytest.raises(ValueError, match="Epochs -> Recording input mismatch"):
        graph.connect(reference, "out", filt, "signal")


def test_mne_values_enter_typed_inputs_from_any_wires():
    class Source(ld.Node):
        out = ld.Out(ld.Any)

    errors = []
    graph = Graph(failed=errors.append)
    source, measure = graph.add(Source), graph.add(plugin.Measure)
    graph.connect(source, "out", measure, "evoked")
    graph.play()
    raw = make_recording()
    source.out = mne.Epochs(raw, preload=True).average()
    graph.flush()
    assert not errors
    assert "peak" in measure.sent
    source.out = raw
    graph.flush()
    assert errors == ["Measure.evoked: Recording -> Evoked input mismatch"]
    graph.pause()


def test_cleaning_nodes_change_a_copy(graph: Graph):
    class Source(ld.Node):
        out = ld.Out(plugin.RecordingType)

    raw = make_recording()
    raw.apply_function(lambda samples: samples + 5e-6 * np.sin(2 * np.pi * 60 * raw.times))
    raw.info["bads"] = ["Oz"]
    before = raw.get_data()
    assert isinstance(before, np.ndarray)
    source = graph.add(Source)
    resample, crop, pick = graph.add(plugin.Resample), graph.add(plugin.Crop), graph.add(plugin.Pick)
    reference, montage = graph.add(plugin.Reference), graph.add(plugin.Montage)
    marked, rebuilt, filt = graph.add(plugin.BadChannels), graph.add(plugin.BadChannels), graph.add(plugin.Filter)
    for node in (resample, crop, pick, reference, montage, marked, rebuilt, filt):
        graph.connect(source, "out", node, "signal")
    graph.play()
    source.out = raw
    resample.rate = 100
    crop.begin, crop.end = 10, 20
    graph.push(pick, "channels")
    pick.channels[0].name, pick.channels[1].name = "Cz", "Pz"
    reference.channels[0].name = "Cz"
    montage.layout = "biosemi64"
    marked.channels[0].name, marked.interpolate = "Fp1", False
    rebuilt.channels[0].name = "Fp1"
    filt.low, filt.notch = 1, 60
    settle(graph)

    resampled, cropped, picked = resample.sent["out"], crop.sent["out"], pick.sent["out"]
    referenced, placed = reference.sent["out"], montage.sent["out"]
    bad, interpolated, filtered = marked.sent["out"], rebuilt.sent["out"], filt.sent["out"]
    assert isinstance(resampled, mne.io.BaseRaw)
    assert isinstance(cropped, mne.io.BaseRaw)
    assert isinstance(picked, mne.io.BaseRaw)
    assert isinstance(referenced, mne.io.BaseRaw)
    assert isinstance(placed, mne.io.BaseRaw)
    assert isinstance(bad, mne.io.BaseRaw)
    assert isinstance(interpolated, mne.io.BaseRaw)
    assert isinstance(filtered, mne.io.BaseRaw)
    assert resampled.info["sfreq"] == 100
    assert len(resampled.times) == 6000
    assert cropped.times[-1] == 10
    assert cropped.first_time == 10
    assert picked.ch_names == ["Cz", "Pz"]
    assert pick.inputs["channels.1.name"].choices == ("", *raw.ch_names)
    zeroed = referenced.get_data("Cz")
    assert isinstance(zeroed, np.ndarray)
    assert not zeroed.any()
    assert not np.allclose(placed.get_montage().get_positions()["ch_pos"]["Cz"], 0)
    assert bad.info["bads"] == ["Oz", "Fp1"]
    assert interpolated.info["bads"] == []
    assert not np.array_equal(interpolated.get_data("Fp1"), raw.get_data("Fp1"))
    smoothed = filtered.get_data()
    assert isinstance(smoothed, np.ndarray)
    assert smoothed.std() < 0.5 * before.std()
    assert raw.info["bads"] == ["Oz"]
    assert np.array_equal(raw.get_data(), before)

    crop.begin = crop.end = None
    settle(graph)
    uncropped = crop.sent["out"]
    assert isinstance(uncropped, mne.io.BaseRaw)
    assert len(uncropped.times) == len(raw.times)


def test_events_table_chooses_the_trials(graph: Graph, files: list):
    load, events = graph.add(plugin.Recording), graph.add(plugin.Events)
    chain(graph, load, events)
    epoch = graph.add(plugin.Epoch)
    graph.connect(load, "out", epoch, "recording")
    load.path = files[0]
    graph.play()
    settle(graph)
    table = events.sent["out"]
    assert isinstance(table, Table)
    assert list(table.columns) == ["time", "label"]
    assert len(table) == 58
    assert table["time"][:2].tolist() == [1, 2]
    assert table["label"][:2].tolist() == ["target", "standard"]
    trials = epoch.sent["out"]
    assert isinstance(trials, mne.BaseEpochs)
    assert len(trials) == 58
    assert trials.baseline == (-0.2, 0)

    epoch.events = Table({"time": [5.0, 9.0, 13.0], "label": [1, 1, 2]})
    epoch.before, epoch.after, epoch.baseline = 0.1, 0.3, False
    settle(graph)
    trials = epoch.sent["out"]
    assert isinstance(trials, mne.BaseEpochs)
    assert trials.event_id == {"1": 1, "2": 2}
    assert trials.events[:, 0].tolist() == [1250, 2250, 3250]
    assert (trials.tmin, trials.tmax, trials.baseline) == (-0.1, 0.3, None)

    epoch.events, epoch.after, epoch.reject = None, 0.5, 9.5
    settle(graph)
    trials = epoch.sent["out"]
    assert isinstance(trials, mne.BaseEpochs)
    assert 0 < len(trials) < 58


def test_events_come_from_a_trigger_channel_without_annotations(graph: Graph):
    class Source(ld.Node):
        out = ld.Out(plugin.RecordingType)

    samples = np.zeros((2, 10 * RATE))
    samples[1, [500, 1000, 1500]] = [1, 2, 1]
    raw = mne.io.RawArray(samples, mne.create_info(["Cz", "STI"], RATE, ["eeg", "stim"]))
    source, events = graph.add(Source), graph.add(plugin.Events)
    chain(graph, source, events)
    graph.play()
    source.out = raw
    graph.flush()
    table = events.sent["out"]
    assert isinstance(table, Table)
    assert table["time"].tolist() == [2, 4, 6]
    assert table["label"].tolist() == ["1", "2", "1"]


def test_ica_fits_in_the_background_and_excludes_without_a_new_fit(graph: Graph):
    class Source(ld.Node):
        out = ld.Out(plugin.RecordingType)

    rng = np.random.default_rng(0)
    times = np.arange(60 * RATE) / RATE
    blink = np.zeros(len(times))
    blink[rng.choice(len(times), 40)] = 1
    blink = np.convolve(blink, np.hanning(RATE // 4), "same")
    sources = np.array([blink, np.sin(2 * np.pi * 10 * times), (3 * times) % 1 - 0.5])
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
    mixing = rng.normal(0, 1, (8, 3))
    mixing[:, 0] = [5, 5, 2, 2, 1, 1, 0.5, 0.5]
    raw = mne.io.RawArray(1e-5 * mixing @ sources, mne.create_info(names, RATE, "eeg"))

    source, ica = graph.add(Source), graph.add(plugin.ICA)
    chain(graph, source, ica)
    ica.components = 3
    graph.play()
    source.out = raw
    graph.flush()
    assert ica.fit is None
    assert ica.sent["out"] is None
    ica.components = 4
    graph.flush()
    ica.components = 3
    graph.flush()
    wait_for(graph, lambda: ica.sent["out"] is not None)
    fit = ica.fit
    assert fit is not None
    assert fit.n_components_ == 3
    fitted = ica.sent["out"]
    assert isinstance(fitted, mne.io.BaseRaw)
    assert np.allclose(fitted.get_data(), raw.get_data())

    traces = fit.get_sources(raw).get_data()
    eye = int(np.argmax([abs(np.corrcoef(trace, blink)[0, 1]) for trace in traces]))
    ica.exclude[0].component = eye
    settle(graph)
    excluded = ica.sent["out"]
    assert isinstance(excluded, mne.io.BaseRaw)
    cleaned, mixed = (abs(np.corrcoef(signal.get_data("Fp1")[0], blink)[0, 1]) for signal in (excluded, raw))
    assert ica.fit is fit
    assert cleaned < 0.05
    assert mixed > 0.5

    errors = []
    graph.failed = errors.append
    ica.components = 20
    wait_for(graph, lambda: errors)
    assert errors[0].startswith("ICA: ")
    assert ica.sent["out"] is None


def test_ica_restarts_an_interrupted_fit_on_play(graph: Graph, monkeypatch: pytest.MonkeyPatch):
    ica = graph.add(plugin.ICA)
    background = Mock()
    monkeypatch.setattr(ica, "run_in_background", background)
    ica.components = 2
    ica.signal = mne.io.RawArray(np.zeros((2, 10)), mne.create_info(["Fp1", "Fp2"], RATE, "eeg"))
    graph.play()
    graph.flush()
    assert background.call_count == 1
    graph.pause()
    graph.play()
    graph.flush()
    assert background.call_count == 2


def test_samples_and_spectrum_send_microvolts(graph: Graph):
    class Source(ld.Node):
        out = ld.Out(plugin.RecordingType)

    times = np.arange(20 * RATE) / RATE
    samples = np.array([10e-6 * np.sin(2 * np.pi * 10 * times), np.zeros(len(times))])
    raw = mne.io.RawArray(samples, mne.create_info(["Cz", "Pz"], RATE, "eeg"))
    source, one, every, spectrum = (
        graph.add(Source),
        graph.add(plugin.Samples),
        graph.add(plugin.Samples),
        graph.add(plugin.Spectrum),
    )
    for node in (one, every, spectrum):
        graph.connect(source, "out", node, "signal")
    one.channel = "Cz"
    graph.play()
    source.out = raw
    settle(graph)
    single, both, time_s = one.sent["samples"], every.sent["samples"], one.sent["time"]
    assert isinstance(single, np.ndarray)
    assert isinstance(both, np.ndarray)
    assert isinstance(time_s, np.ndarray)
    assert single.shape == (5000,)
    assert single.max() == pytest.approx(10, abs=0.1)
    assert both.shape == (2, 5000)
    assert time_s[-1] == times[-1]
    frequencies, power = spectrum.sent["frequencies"], spectrum.sent["power"]
    assert isinstance(frequencies, np.ndarray)
    assert isinstance(power, np.ndarray)
    assert frequencies[0] >= 1
    assert frequencies[-1] <= 40
    assert power.shape == (2, len(frequencies))
    assert frequencies[power[0].argmax()] == pytest.approx(10, abs=0.5)
    assert np.trapezoid(power[0], frequencies) == pytest.approx(50, rel=0.1)


@pytest.mark.usefixtures("app")
def test_nodes_draw_mne_figures(graph: Graph, files: list):
    load, montage, epoch = graph.add(plugin.Recording), graph.add(plugin.Montage), graph.add(plugin.Epoch)
    average, topomap = graph.add(plugin.Average), graph.add(plugin.Topomap)
    chain(graph, load, montage, epoch, average, topomap)
    ica, spectrum = graph.add(plugin.ICA), graph.add(plugin.Spectrum)
    graph.connect(load, "out", ica, "signal")
    graph.connect(epoch, "out", spectrum, "signal")
    load.path, ica.components = files[0], 6
    topomap.times[0].time = 0.4
    graph.play()
    wait_for(graph, lambda: ica.sent.get("out") is not None)
    settle(graph)
    drawn = []
    graph.updated = drawn.append
    for node in (load, montage, epoch, average, ica, spectrum):
        view = node.make_figure()
        node.draw(view)
        assert view.image is None
        wait_for(graph, lambda node=node: node in drawn)
        node.draw(view)
        image = view.image
        assert image is not None
        assert image.width() > 100, type(node).__name__
    view = topomap.make_figure()
    topomap.draw(view)
    image = view.image
    assert image is topomap.sent["out"]
    assert image is not None
    assert image.width() > 100

    loaded = load.sent["out"]
    assert isinstance(loaded, mne.io.BaseRaw)
    bare = loaded.copy().set_montage(None)
    assert ica.plot(bare).get_size_inches().tolist() == [8, 8]


def test_save_writes_on_the_trigger_and_inputs_open_the_file(graph: Graph, files: list, tmp_path: pathlib.Path):
    load, epoch, save = graph.add(plugin.Recording), graph.add(plugin.Epoch), graph.add(plugin.Save)
    chain(graph, load, epoch, save)
    average = graph.add(plugin.Average)
    path = tmp_path / "trials-epo.fif"
    load.path, save.path = files[0], str(path)
    graph.play()
    settle(graph)
    assert not path.exists()
    save.save = True
    settle(graph)
    graph.set_file(average, "epochs", str(path))
    graph.flush()
    evoked = average.sent["out"]
    assert isinstance(evoked, mne.Evoked)
    assert evoked.nave == 58


def test_iterator_runs_the_pipeline_once_per_file(graph: Graph, files: list):
    paths, iterator, load = graph.add(List), graph.add(Iterator), graph.add(plugin.Recording)
    epoch, average, measure = graph.add(plugin.Epoch), graph.add(plugin.Average), graph.add(plugin.Measure)
    chain(graph, paths, iterator, load, epoch, average, measure)
    peaks = graph.add(List)
    graph.connect(measure, "peak", peaks, "append")
    average.condition = "target"
    graph.send(paths, "value", files)
    graph.play()
    wait_for(graph, lambda: len(read_collected(peaks)) == len(files))
    assert peaks.sent["out"] == pytest.approx([6, 6, 6], abs=0.6)


def test_iterator_waits_for_the_ica_fit_of_each_file(graph: Graph, files: list):
    paths, iterator, load, ica = (
        graph.add(List),
        graph.add(Iterator),
        graph.add(plugin.Recording),
        graph.add(plugin.ICA),
    )
    epoch, average, measure = graph.add(plugin.Epoch), graph.add(plugin.Average), graph.add(plugin.Measure)
    chain(graph, paths, iterator, load, ica, epoch, average, measure)
    peaks = graph.add(List)
    graph.connect(measure, "peak", peaks, "append")
    ica.components = 3
    average.condition = "target"
    graph.send(paths, "value", files)
    graph.play()
    wait_for(graph, lambda: len(read_collected(peaks)) == len(files))
    assert peaks.sent["out"] == pytest.approx([6, 6, 6], abs=0.6)
