import json
import time
from itertools import pairwise
from unittest.mock import Mock

import numpy as np
import pytest

import labdag as ld
from labdag.graph import Graph
from labdag.plugins.default.functions.arrays import Iterator
from labdag.plugins.default.objects import List
from labdag.tables import Table

mne = pytest.importorskip("mne")
import labdag.plugins.mne as m  # noqa: E402

RATE = 250


def recording(seed=0):
    """Builds a minute of 32-channel EEG with a 6 uV response to targets and 2 uV to standards.

    Each response peaks 0.4 s after its event.
    """
    names = mne.channels.make_standard_montage("biosemi32").ch_names
    samples = np.random.default_rng(seed).normal(0, 1e-6, (32, 60 * RATE))
    onsets = np.arange(1.0, 59)
    labels = ["target" if i % 4 == 0 else "standard" for i in range(len(onsets))]
    bump = np.hanning(RATE // 5) * 1e-6
    for onset, label in zip(onsets, labels, strict=True):
        at = int((onset + 0.3) * RATE)
        samples[:, at : at + len(bump)] += bump * (6 if label == "target" else 2)
    raw = mne.io.RawArray(samples, mne.create_info(names, RATE, "eeg"))
    raw.set_montage("biosemi32")
    raw.set_annotations(mne.Annotations(onsets, 0, labels))
    return raw


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("recordings")
    paths = [str(folder / f"sub-{subject}_raw.fif") for subject in range(3)]
    for subject, path in enumerate(paths):
        recording(subject).save(path)
    return paths


@pytest.fixture
def graph():
    graph = Graph(failed=pytest.fail)
    yield graph
    graph.pause()


def chain(graph, *steps):
    """Adds a node per class and wires each `out` to the first input of the next node."""
    nodes = [graph.add(cls) for cls in steps]
    for source, target in pairwise(nodes):
        graph.connect(source, "out", target, next(iter(target.inputs)))
    return nodes


def wait_for(graph, condition, timeout=30):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "Timed out waiting for the worker thread"
        graph.flush()
        time.sleep(0.002)


def test_erp_flows_along_data_wires_and_survives_a_save(graph, files):
    load, filt, epoch, target = chain(graph, m.Recording, m.Filter, m.Epoch, m.Average)
    standard, contrast, measure = (graph.add(cls) for cls in (m.Average, m.Contrast, m.Measure))
    graph.connect(epoch, "out", standard, "epochs")
    graph.connect(target, "out", contrast, "a")
    graph.connect(standard, "out", contrast, "b")
    graph.connect(contrast, "out", measure, "evoked")
    load.path = files[0]
    filt.low, filt.high = 0.5, 30
    target.condition, standard.condition, measure.channel = "target", "standard", "Cz"
    graph.play()
    graph.flush()

    assert all(node.inputs[port].type != ld.Trigger for *_, node, port in graph.links)
    assert target.inputs["condition"].choices == ("", "standard", "target")
    assert measure.inputs["channel"].choices[:3] == ("", "Fp1", "AF3")
    assert target.sent["out"].nave == 15 and standard.sent["out"].nave == 43
    assert measure.sent["peak"] == pytest.approx(4, abs=0.6)
    assert measure.sent["latency"] == pytest.approx(0.4, abs=0.03)

    wide = measure.sent["mean"]
    measure.begin, measure.end = 0.35, 0.45
    graph.flush()
    assert measure.sent["mean"] > 2 * wide
    peak = measure.sent["peak"]
    filt.high = 3
    graph.flush()
    assert measure.sent["peak"] < 0.8 * peak

    saved = json.loads(json.dumps(graph.dump()))
    restored = Graph(failed=pytest.fail)
    nodes = restored.load(saved, [m.Recording, m.Filter, m.Epoch, m.Average, m.Contrast, m.Measure])
    restored.play()
    restored.flush()
    assert nodes[-1].sent["peak"] == measure.sent["peak"]
    restored.pause()


def test_cleaning_nodes_pass_on_the_type_they_receive(graph):
    _, pick, _, reference = chain(graph, m.Recording, m.Pick, m.Epoch, m.Reference)
    contrast, filt = graph.add(m.Contrast), graph.add(m.Filter)
    assert graph.resolve(pick, "out") == m.RecordingType
    assert graph.resolve(reference, "out") == m.EpochsType
    with pytest.raises(ValueError, match="Recording -> Evoked input mismatch"):
        graph.connect(pick, "out", contrast, "a")
    with pytest.raises(ValueError, match="Epochs -> Recording input mismatch"):
        graph.connect(reference, "out", filt, "data")


def test_mne_values_enter_typed_inputs_from_any_wires():
    class Source(ld.Node):
        out = ld.Out(ld.Any)

    errors = []
    graph = Graph(failed=errors.append)
    source, measure = graph.add(Source), graph.add(m.Measure)
    graph.connect(source, "out", measure, "evoked")
    graph.play()
    raw = recording()
    source.out = mne.Epochs(raw, preload=True).average()
    graph.flush()
    assert not errors and "peak" in measure.sent
    source.out = raw
    graph.flush()
    assert errors == ["Measure.evoked: Recording -> Evoked input mismatch"]
    graph.pause()


def test_cleaning_nodes_change_a_copy(graph):
    class Source(ld.Node):
        out = ld.Out(m.RecordingType)

    raw = recording()
    raw.apply_function(lambda samples: samples + 5e-6 * np.sin(2 * np.pi * 60 * raw.times))
    raw.info["bads"] = ["Oz"]
    before = raw.get_data()
    source = graph.add(Source)
    nodes = {cls: graph.add(cls) for cls in (m.Resample, m.Crop, m.Pick, m.Reference, m.Montage)}
    marked, rebuilt, filt = graph.add(m.BadChannels), graph.add(m.BadChannels), graph.add(m.Filter)
    for node in (*nodes.values(), marked, rebuilt, filt):
        graph.connect(source, "out", node, "data")
    graph.play()
    source.out = raw
    nodes[m.Resample].rate = 100
    nodes[m.Crop].begin, nodes[m.Crop].end = 10, 20
    graph.push(nodes[m.Pick], "channels")
    nodes[m.Pick].channels[0].name, nodes[m.Pick].channels[1].name = "Cz", "Pz"
    nodes[m.Reference].channels[0].name = "Cz"
    nodes[m.Montage].layout = "biosemi64"
    marked.channels[0].name, marked.interpolate = "Fp1", False
    rebuilt.channels[0].name = "Fp1"
    filt.low, filt.notch = 1, 60
    graph.flush()

    results = {cls: node.sent["out"] for cls, node in nodes.items()}
    assert results[m.Resample].info["sfreq"] == 100 and len(results[m.Resample].times) == 6000
    assert results[m.Crop].times[-1] == 10 and results[m.Crop].first_time == 10
    assert results[m.Pick].ch_names == ["Cz", "Pz"]
    assert nodes[m.Pick].inputs["channels.1.name"].choices == ("", *raw.ch_names)
    assert not results[m.Reference].get_data("Cz").any()
    assert not np.allclose(results[m.Montage].get_montage().get_positions()["ch_pos"]["Cz"], 0)
    assert marked.sent["out"].info["bads"] == ["Oz", "Fp1"]
    assert rebuilt.sent["out"].info["bads"] == []
    assert not np.array_equal(rebuilt.sent["out"].get_data("Fp1"), raw.get_data("Fp1"))
    assert filt.sent["out"].get_data().std() < 0.5 * before.std()
    assert raw.info["bads"] == ["Oz"] and np.array_equal(raw.get_data(), before)

    nodes[m.Crop].begin = nodes[m.Crop].end = None
    graph.flush()
    assert len(nodes[m.Crop].sent["out"].times) == len(raw.times)


def test_events_table_chooses_the_trials(graph, files):
    load, events = chain(graph, m.Recording, m.Events)
    epoch = graph.add(m.Epoch)
    graph.connect(load, "out", epoch, "recording")
    load.path = files[0]
    graph.play()
    graph.flush()
    table = events.sent["out"]
    assert list(table.columns) == ["time", "label"] and len(table) == 58
    assert table["time"][:2].tolist() == [1, 2]
    assert table["label"][:2].tolist() == ["target", "standard"]
    assert len(epoch.sent["out"]) == 58 and epoch.sent["out"].baseline == (-0.2, 0)

    epoch.events = Table({"time": [5.0, 9.0, 13.0], "label": [1, 1, 2]})
    epoch.before, epoch.after, epoch.baseline = 0.1, 0.3, False
    graph.flush()
    trials = epoch.sent["out"]
    assert trials.event_id == {"1": 1, "2": 2}
    assert trials.events[:, 0].tolist() == [1250, 2250, 3250]
    assert (trials.tmin, trials.tmax, trials.baseline) == (-0.1, 0.3, None)

    epoch.events, epoch.after, epoch.reject = None, 0.5, 9.5
    graph.flush()
    assert 0 < len(epoch.sent["out"]) < 58


def test_events_come_from_a_trigger_channel_without_annotations(graph):
    class Source(ld.Node):
        out = ld.Out(m.RecordingType)

    samples = np.zeros((2, 10 * RATE))
    samples[1, [500, 1000, 1500]] = [1, 2, 1]
    raw = mne.io.RawArray(samples, mne.create_info(["Cz", "STI"], RATE, ["eeg", "stim"]))
    source, events = chain(graph, Source, m.Events)
    graph.play()
    source.out = raw
    graph.flush()
    assert events.sent["out"]["time"].tolist() == [2, 4, 6]
    assert events.sent["out"]["label"].tolist() == ["1", "2", "1"]


def test_ica_fits_in_the_background_and_excludes_without_a_new_fit(graph):
    class Source(ld.Node):
        out = ld.Out(m.RecordingType)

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

    source, ica = chain(graph, Source, m.ICA)
    ica.components = 3
    graph.play()
    source.out = raw
    graph.flush()
    assert ica.fit is None and ica.sent["out"] is None
    ica.components = 4
    graph.flush()
    ica.components = 3
    graph.flush()
    wait_for(graph, lambda: ica.sent["out"] is not None)
    assert ica.fit.n_components_ == 3
    assert np.allclose(ica.sent["out"].get_data(), raw.get_data())

    fit = ica.fit
    traces = fit.get_sources(raw).get_data()
    eye = int(np.argmax([abs(np.corrcoef(trace, blink)[0, 1]) for trace in traces]))
    ica.exclude[0].component = eye
    graph.flush()
    cleaned, mixed = (
        abs(np.corrcoef(data.get_data("Fp1")[0], blink)[0, 1]) for data in (ica.sent["out"], raw)
    )
    assert ica.fit is fit and cleaned < 0.05 < 0.5 < mixed

    errors = []
    graph.failed = errors.append
    ica.components = 20
    wait_for(graph, lambda: errors)
    assert errors[0].startswith("ICA: ") and ica.sent["out"] is None


def test_ica_restarts_an_interrupted_fit_on_play(graph, monkeypatch):
    ica = graph.add(m.ICA)
    background = Mock()
    monkeypatch.setattr(ica, "background", background)
    ica.components = 2
    ica.data = mne.io.RawArray(np.zeros((2, 10)), mne.create_info(["Fp1", "Fp2"], RATE, "eeg"))
    graph.play()
    graph.flush()
    assert background.call_count == 1
    graph.pause()
    graph.play()
    graph.flush()
    assert background.call_count == 2


def test_samples_and_spectrum_send_microvolts(graph):
    class Source(ld.Node):
        out = ld.Out(m.RecordingType)

    times = np.arange(20 * RATE) / RATE
    samples = np.array([10e-6 * np.sin(2 * np.pi * 10 * times), np.zeros(len(times))])
    raw = mne.io.RawArray(samples, mne.create_info(["Cz", "Pz"], RATE, "eeg"))
    source, one, every, spectrum = (
        graph.add(cls) for cls in (Source, m.Samples, m.Samples, m.Spectrum)
    )
    for node in (one, every, spectrum):
        graph.connect(source, "out", node, "data")
    one.channel = "Cz"
    graph.play()
    source.out = raw
    graph.flush()
    assert one.sent["samples"].shape == (5000,)
    assert one.sent["samples"].max() == pytest.approx(10, abs=0.1)
    assert every.sent["samples"].shape == (2, 5000) and one.sent["time"][-1] == times[-1]
    frequencies, power = spectrum.sent["frequencies"], spectrum.sent["power"]
    assert frequencies[0] >= 1 and frequencies[-1] <= 40 and power.shape == (2, len(frequencies))
    assert frequencies[power[0].argmax()] == pytest.approx(10, abs=0.5)
    assert np.trapezoid(power[0], frequencies) == pytest.approx(50, rel=0.1)


def test_nodes_draw_mne_figures(app, graph, files):
    load, montage, epoch, average, topomap = chain(
        graph, m.Recording, m.Montage, m.Epoch, m.Average, m.Topomap
    )
    ica, spectrum = graph.add(m.ICA), graph.add(m.Spectrum)
    graph.connect(load, "out", ica, "data")
    graph.connect(epoch, "out", spectrum, "data")
    load.path, ica.components = files[0], 6
    topomap.times[0].time = 0.4
    graph.play()
    wait_for(graph, lambda: ica.sent.get("out") is not None)
    for node in (load, montage, epoch, average, topomap, ica, spectrum):
        view = node.figure()
        assert view.image is None
        node.draw(view)
        assert view.image.width() > 100, type(node).__name__
    assert topomap.sent["out"] is not None

    bare = load.sent["out"].copy().set_montage(None)
    assert ica.plot(bare).get_size_inches().tolist() == [8, 8]


def test_save_writes_on_the_trigger_and_inputs_open_the_file(graph, files, tmp_path):
    load, _, save = chain(graph, m.Recording, m.Epoch, m.Save)
    average = graph.add(m.Average)
    path = tmp_path / "trials-epo.fif"
    load.path, save.path = files[0], str(path)
    graph.play()
    graph.flush()
    assert not path.exists()
    save.save = True
    graph.flush()
    graph.set_file(average, "epochs", str(path))
    graph.flush()
    assert average.sent["out"].nave == 58


def test_iterator_runs_the_pipeline_once_per_file(graph, files):
    paths, *_, average, measure = chain(
        graph, List, Iterator, m.Recording, m.Epoch, m.Average, m.Measure
    )
    peaks = graph.add(List)
    graph.connect(measure, "peak", peaks, "append")
    average.condition = "target"
    paths.value = files
    graph.play()
    for _ in range(10):
        graph.flush()
    assert peaks.sent["out"] == pytest.approx([6, 6, 6], abs=0.6)


def test_iterator_waits_for_the_ica_fit_of_each_file(graph, files):
    paths, _, _, ica, _, average, measure = chain(
        graph, List, Iterator, m.Recording, m.ICA, m.Epoch, m.Average, m.Measure
    )
    peaks = graph.add(List)
    graph.connect(measure, "peak", peaks, "append")
    ica.components = 3
    average.condition = "target"
    paths.value = files
    graph.play()
    wait_for(graph, lambda: len(peaks.sent.get("out") or ()) == len(files))
    assert peaks.sent["out"] == pytest.approx([6, 6, 6], abs=0.6)
