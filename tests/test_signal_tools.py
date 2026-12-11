from __future__ import annotations

import pathlib
import sys
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from labdag.graph import Graph
from labdag.node import Node
from labdag.plugins.default.functions import Convert, signals
from labdag.plugins.default.objects import Signal as SignalNode
from labdag.plugins.default.system.microphone import Microphone
from labdag.signals import Signal, SignalType


def sent_signal(node: Node, port: str = "out") -> Signal:
    """Returns the signal that the node last sent on the port."""
    clip = node.sent[port]
    assert isinstance(clip, Signal)
    return clip


def sent_array(node: Node, port: str) -> np.ndarray:
    """Returns the array that the node last sent on the port."""
    array = node.sent[port]
    assert isinstance(array, np.ndarray)
    return array


def process(kind: type[Node], samples: list | np.ndarray, **settings: object) -> np.ndarray:
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(kind)
    for port, value in settings.items():
        graph.send(node, port, value)
    graph.send(node, "signal", np.asarray(samples, dtype=np.float32))
    graph.play()
    graph.flush()
    assert errors == []
    assert set(node.outputs) == {"out"}
    assert graph.resolve(node, "out") == SignalType
    return sent_signal(node).samples


def test_gain_scales_samples_by_decibels():
    np.testing.assert_allclose(process(signals.Gain, [-2, 1], decibels=-6.0206), [-1, 0.5])


def test_mix_pads_and_weights_tracks():
    graph = Graph()
    node = graph.add(signals.Mix)
    graph.push(node, "tracks")
    first, second = node.tracks
    first.signal = np.array([0, 1, 2], np.float32)
    second.signal = np.array([0.25, 0.5], np.float32)
    second.gain = 2
    graph.play()
    graph.flush()
    np.testing.assert_array_equal(sent_signal(node).samples, np.array([0.5, 2, 2], np.float32), strict=True)
    second.signal = np.array([[0.25, 0.5], [0.5, 0.25]], np.float32)
    graph.flush()
    np.testing.assert_array_equal(sent_signal(node).samples, [[0.5, 1], [2, 1.5], [2, 2]])


def test_resample_handles_nyquist_and_odd_lengths():
    expanded = process(signals.Resample, [1, -1, 1, -1], input_rate=4, output_rate=8)
    np.testing.assert_allclose(expanded, [1, 0, -1, 0, 1, 0, -1, 0])
    reduced = process(signals.Resample, expanded, input_rate=8, output_rate=4)
    np.testing.assert_allclose(reduced, [1, -1, 1, -1])
    tone = np.cos(2 * np.pi * np.arange(9) / 9)
    np.testing.assert_allclose(
        process(signals.Resample, tone, input_rate=9, output_rate=7),
        np.cos(2 * np.pi * np.arange(7) / 7),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("mode", "kind", "edges"),
    [
        ("Low pass", "lowpass", 8),
        ("High pass", "highpass", 8),
        ("Band pass", "bandpass", (8, 16)),
        ("Notch", "bandstop", (8, 16)),
    ],
)
def test_frequency_filter_matches_one_pass_across_block_edges(mode: str, kind: str, edges: int | tuple):
    graph = Graph()
    node = graph.add(signals.FrequencyFilter)
    node.mode, node.cutoff, node.high_cutoff = mode, 8, 16
    graph.play()
    stereo = np.random.default_rng(12).normal(size=(200, 2)).astype(np.float32)
    blocks = []
    for block in np.split(stereo, [1, 27, 27, 32, 147]):
        node.signal = Signal(block, 64)
        graph.flush()
        clip = sent_signal(node)
        assert clip.sample_rate == 64
        assert clip.samples.shape == block.shape
        blocks.append(clip.samples)
    expected = signal.sosfilt(signal.butter(4, edges, kind, fs=64, output="sos"), stereo, axis=0)
    np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-7)
    assert not graph.copy_failures()


def test_frequency_filter_resets_history_when_channel_names_change_order():
    graph = Graph(failed=pytest.fail)
    node = graph.add(signals.FrequencyFilter)
    node.cutoff = 5
    node.signal = Signal(np.column_stack((np.ones(128), np.zeros(128))), 100, ("A", "B"))
    graph.play()
    graph.flush()
    assert sent_signal(node).samples[-1, 0] == pytest.approx(1)
    node.signal = Signal(np.zeros((2, 2)), 100, ("B", "A"))
    graph.flush()
    assert sent_signal(node).channels == ("B", "A")
    np.testing.assert_array_equal(sent_signal(node).samples, np.zeros((2, 2)))


def test_frequency_filter_applies_controls_on_the_next_block_and_resets_on_restart():
    graph = Graph()
    node = graph.add(signals.FrequencyFilter)
    graph.play()
    block = np.ones(6, np.float32)
    node.signal = block
    graph.flush()
    previous = node.sent["out"]
    node.cutoff = 2000
    graph.flush()
    assert node.sent["out"] is previous
    expected = process(signals.FrequencyFilter, block, cutoff=2000)
    node.signal = block
    graph.flush()
    np.testing.assert_array_equal(sent_signal(node).samples, expected)
    node.signal = block
    graph.flush()
    assert not np.array_equal(sent_signal(node).samples, expected)
    graph.pause()
    graph.play()
    node.signal = block
    graph.flush()
    np.testing.assert_array_equal(sent_signal(node).samples, expected)
    node.signal = Signal(np.zeros((2, 2)), 8000)
    graph.flush()
    np.testing.assert_array_equal(sent_signal(node).samples, np.zeros((2, 2)))
    assert not graph.copy_failures()


def test_frequency_filter_reprocesses_a_selected_file_from_rest(tmp_path: pathlib.Path):

    path = tmp_path / "tone.wav"
    samples = np.ones(10, np.float32)
    sf.write(path, samples, 8000, subtype="FLOAT")
    graph = Graph()
    node = graph.add(signals.FrequencyFilter)
    graph.set_file(node, "signal", str(path))
    graph.play()
    graph.flush()
    first = sent_signal(node).samples
    node.cutoff = 500
    graph.flush()
    assert not np.array_equal(first, sent_signal(node).samples)
    node.cutoff = 1000
    graph.flush()
    np.testing.assert_array_equal(sent_signal(node).samples, first)
    assert not graph.copy_failures()


@pytest.mark.parametrize(
    ("mode", "cutoff", "high"),
    [("Low pass", 0, 1), ("High pass", 32, 1), ("Band pass", 8, 8), ("Notch", 8, 32)],
)
def test_frequency_filter_rejects_invalid_cutoffs(mode: str, cutoff: int, high: int):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(signals.FrequencyFilter)
    node.mode, node.cutoff, node.high_cutoff = mode, cutoff, high
    node.signal = Signal(np.ones(4), 64)
    graph.play()
    graph.flush()
    assert len(errors) == 1
    assert "cutoff" in errors[0].lower()
    assert not node.sent


def test_resample_keeps_channels_independent():
    indexes = np.arange(16)
    stereo = np.column_stack([np.ones(16), (-1) ** indexes])
    downsampled = process(signals.Resample, stereo, input_rate=16, output_rate=8)
    np.testing.assert_allclose(downsampled, np.column_stack([np.ones(8), np.zeros(8)]))


@pytest.mark.parametrize("kind", [signals.Resample, signals.FrequencyFilter])
def test_transforms_accept_empty_arrays(kind: type[Node]):
    assert process(kind, []).size == 0


@pytest.mark.parametrize("frames", [63, 64])
def test_spectrum_reports_frequency_and_power_per_channel(frames: int):
    graph = Graph()
    node = graph.add(signals.Spectrum)
    phase = 2 * np.pi * np.arange(frames) / frames
    node.signal = Signal(np.column_stack([np.cos(5 * phase), 0.5 * np.sin(15 * phase)]), frames * 2)
    graph.play()
    graph.flush()
    hz, power = sent_array(node, "frequencies"), sent_array(node, "power")
    np.testing.assert_array_equal(hz, 2 * np.arange(frames // 2 + 1))
    np.testing.assert_array_equal(hz[power.argmax(axis=0)], [10, 30])
    np.testing.assert_allclose(power.sum(axis=0) * 2, [0.5, 0.125], rtol=1e-6)
    node.sample_rate = 100
    node.signal = np.ones(5)
    graph.flush()
    np.testing.assert_array_equal(node.sent["frequencies"], [0, 20, 40])
    assert sent_array(node, "power").shape == (3,)
    assert sent_array(node, "power")[0] > 0
    node.signal = np.empty((0, 2))
    graph.flush()
    assert sent_array(node, "frequencies").shape == (0,)
    assert sent_array(node, "power").shape == (0, 2)
    assert not graph.copy_failures()


def test_peaks_reports_absolute_heights_and_indexes_within_each_block():
    graph = Graph()
    node = graph.add(signals.Peaks)
    node.signal = np.array([-2, 5, -7, 4])
    graph.play()
    graph.flush()
    np.testing.assert_array_equal(node.sent["indexes"], [2])
    np.testing.assert_array_equal(node.sent["heights"], [7])
    samples = np.array([0, 4, 0, -7, 0, 0, 1, 0, 3, 0])
    node.signal = Signal(np.column_stack([np.zeros_like(samples), samples]), 8000)
    node.channel = 1
    node.distance = 3
    node.prominence = 2
    graph.flush()
    np.testing.assert_array_equal(node.sent["indexes"], [3, 8])
    np.testing.assert_array_equal(node.sent["heights"], [7, 3])
    node.signal = np.empty((0, 2))
    graph.flush()
    assert sent_array(node, "indexes").size == sent_array(node, "heights").size == 0
    assert not graph.copy_failures()


def test_level_measures_one_channel_and_handles_silence_and_empty_blocks():
    graph = Graph()
    node = graph.add(signals.Level)
    node.channel = 1
    node.signal = Signal(np.array([[0, -1], [0, 0], [0, 0], [0, 0]]), 8000)
    graph.play()
    graph.flush()
    assert node.sent == {"rms": 0.5, "peak": 1, "dbfs": pytest.approx(-6.0206)}
    for block in (np.zeros((3, 2)), np.empty((0, 2))):
        node.signal = block
        graph.flush()
        assert node.sent == {"rms": 0, "peak": 0, "dbfs": -np.inf}
    assert not graph.copy_failures()


def test_signal_rejects_other_shapes_and_invalid_rates():
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(signals.Resample)
    node.signal = np.ones((2, 2, 2))
    graph.play()
    graph.flush()
    assert errors == ["Resample: A signal requires real samples in a mono or frames-by-channels array."]
    node.input_rate = 0
    node.signal = np.ones(2)
    graph.flush()
    assert errors[-1] == "Resample: Sample rate must be positive and finite."


def test_signal_pipeline_keeps_channels_and_rates_until_convert(tmp_path: pathlib.Path):

    path = tmp_path / "source.wav"
    samples = np.array([[0.5, -0.5], [1, -1], [0.25, -0.25], [0, 0]], dtype=np.float32)
    sf.write(path, samples, 8000, subtype="FLOAT")
    graph = Graph()
    source, gain, resample, convert = (
        graph.add(SignalNode),
        graph.add(signals.Gain),
        graph.add(signals.Resample),
        graph.add(Convert),
    )
    graph.set_file(source, "value", str(path))
    resample.output_rate = 16000
    graph.connect(source, "out", gain, "signal")
    graph.connect(gain, "out", resample, "signal")
    graph.connect(resample, "out", convert, "value")
    convert.to = "Array"
    graph.play()
    graph.flush()
    for node in (source, gain, resample):
        assert set(node.outputs) == {"out"}
        assert graph.resolve(node, "out") == SignalType
    assert sent_signal(gain).sample_rate == 8000
    clip = sent_signal(resample)
    assert clip.sample_rate == 16000
    assert convert.sent["out"] is clip.samples
    np.testing.assert_allclose(sent_array(convert, "out")[::2], samples, atol=1e-6)


def test_mix_accepts_arrays_with_signals_and_detects_conflicting_rates():
    errors = []
    graph = Graph(failed=errors.append)
    mix = graph.add(signals.Mix)
    graph.push(mix, "tracks")
    first, second = mix.tracks
    first.signal = Signal(np.array([0.25, 0.5]), 16000)
    second.signal = np.array([0.5, -0.25])
    graph.play()
    graph.flush()
    assert set(mix.outputs) == {"out"}
    assert graph.resolve(mix, "out") == SignalType
    assert sent_signal(mix).sample_rate == 16000
    np.testing.assert_array_equal(sent_signal(mix).samples, [0.75, 0.25])
    first.signal = Signal(np.array([[0.25, 0.5], [0.5, -0.25]]), 16000)
    second.signal = np.array([[0.5], [-0.25]])
    graph.flush()
    np.testing.assert_array_equal(sent_signal(mix).samples, [[0.75, 1.0], [0.25, -0.5]])
    second.signal = Signal(np.ones(2), 8000)
    graph.flush()
    assert len(errors) == 1
    assert "same sample rate" in errors[0]


def test_microphone_reports_overflow_without_blocking_capture(monkeypatch: pytest.MonkeyPatch):
    driver = Mock()
    driver.query_devices.return_value = []
    monkeypatch.setitem(sys.modules, "sounddevice", driver)
    monkeypatch.setattr("labdag.graph.BACKLOG", 1)
    errors = []
    graph = Graph(failed=errors.append)
    mic = graph.add(Microphone)
    graph.play()
    graph.flush()
    capture = driver.InputStream.call_args.kwargs["callback"]
    samples = np.ones((8, 1), np.float32)
    overflow = SimpleNamespace(input_overflow=True)

    def capture_blocks():
        capture(samples, 8, None, overflow)
        capture(samples, 8, None, None)
        capture(samples, 8, None, None)

    worker = Thread(target=capture_blocks)
    worker.start()
    try:
        worker.join(1)
        assert not worker.is_alive()
        assert graph.pending.qsize() == 1
        graph.flush()
        block = sent_signal(mic)
        assert block.sample_rate == 48000
        np.testing.assert_array_equal(block.samples, samples[:, 0])
        assert errors == [
            ("Microphone: The graph backlog dropped 16 samples. The input device dropped audio samples during capture.")
        ]
        # A full graph can contain only work from other nodes when capture stops.
        graph.queue(lambda: None)
        capture(samples, 8, None, None)
        graph.pause()
        assert errors[1:] == ["Microphone: The graph backlog dropped 8 samples."]
    finally:
        graph.pause()
        worker.join(1)
