from __future__ import annotations

import pathlib
import pickle
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

import labdag as ld
from labdag.graph import Graph
from labdag.plugins.default.functions.arrays import Mean
from labdag.plugins.default.functions.signals import Gain
from labdag.plugins.default.objects import Signal as SignalNode
from labdag.signals import Signal, SignalType


@pytest.mark.parametrize("channels", [1, 2])
def test_audio_file_preserves_samples_rate_and_channels(tmp_path: pathlib.Path, channels: int):
    samples = np.linspace(-1, 1, 8, dtype=np.float32)
    if channels == 2:
        samples = np.column_stack((samples, -samples))
    path = tmp_path / "clip.wav"
    sf.write(path, samples, 32000, subtype="FLOAT")
    load = SignalType.load_file
    assert load is not None
    clip = load(str(path))
    assert clip.sample_rate == 32000
    np.testing.assert_array_equal(clip.samples, samples, strict=True)
    restored = pickle.loads(pickle.dumps(clip))  # noqa: S301 - The test reads records it just wrote.
    assert restored.sample_rate == clip.sample_rate
    np.testing.assert_array_equal(restored.samples, samples, strict=True)


def test_signal_object_passes_signals_and_applies_rate_to_arrays():
    graph = Graph()
    source = graph.add(SignalNode)
    receiver = graph.add(SignalNode)
    graph.connect(source, "out", receiver, "value")
    source.sample_rate = 8000
    source.value = np.array([[0, 0.5], [0.75, -0.5]], np.float32)
    graph.play()
    graph.flush()
    clip = receiver.sent["out"]
    assert isinstance(clip, Signal)
    assert clip is source.sent["out"]
    assert clip.sample_rate == 8000
    np.testing.assert_array_equal(clip.samples, source.value)
    preview = Mock()
    preview.width.return_value = 256
    receiver.draw(preview)
    [(_, times)], levels = preview.plot.call_args.args
    np.testing.assert_array_equal(times, [0, 1 / 8000])
    np.testing.assert_array_equal(levels, [0, 0.75])
    stored = Signal(np.zeros(2, np.float32), 24000)
    source.value = stored
    graph.flush()
    assert receiver.sent["out"] is stored
    source.sample_rate = 44100
    graph.flush()
    assert source.sent["out"] is stored
    assert stored.sample_rate == 24000
    graph.disconnect(source, "out", receiver, "value")
    graph.flush()
    assert receiver.sent["out"] is None
    receiver.draw(preview)
    assert preview.plot.call_args.args[1].size == 0
    graph.pause()


def test_signal_object_restores_file_after_save_and_disconnect(tmp_path: pathlib.Path):
    path = tmp_path / "source.wav"
    sf.write(path, np.array([0.5, -0.25]), 22050, subtype="FLOAT")
    graph = Graph()
    source = graph.add(SignalNode)
    receiver = graph.add(SignalNode)
    graph.set_file(receiver, "value", str(path))
    graph.connect(source, "out", receiver, "value")
    saved = graph.dump()
    graph = Graph()
    source, receiver = graph.load(saved, [SignalNode])
    assert isinstance(source, SignalNode)
    graph.play()
    source.value = np.ones(3, np.float32)
    graph.flush()
    wired = receiver.sent["out"]
    assert isinstance(wired, Signal)
    assert wired.sample_rate == 48000
    graph.disconnect(source, "out", receiver, "value")
    graph.flush()
    restored = receiver.sent["out"]
    assert isinstance(restored, Signal)
    assert restored.sample_rate == 22050
    np.testing.assert_array_equal(restored.samples, [0.5, -0.25])
    graph.set_file(receiver, "value", "")
    graph.flush()
    assert receiver.sent["out"] is None
    graph.pause()


def test_signal_names_its_channels_and_gives_an_array_input_its_samples():
    stereo = Signal(np.ones((4, 2)), 1000, ("left", "right"))
    assert str(stereo) == "4 frames, 2 channels (left, right), 1000 Hz"
    with pytest.raises(ValueError, match="3 names label 2 channels"):
        Signal(np.ones((4, 2)), 1000, ("left", "right", "center"))
    graph = Graph(failed=pytest.fail)
    source, gain, mean = graph.add(SignalNode), graph.add(Gain), graph.add(Mean)
    graph.connect(source, "out", gain, "signal")
    graph.connect(gain, "out", mean, "array")
    assert graph.resolve(mean, "array") == ld.Array
    source.value = stereo
    graph.play()
    graph.flush()
    gained = gain.sent["out"]
    assert isinstance(gained, Signal)
    assert gained.channels == ("left", "right")
    assert isinstance(mean.values["array"], np.ndarray)
    assert mean.sent["out"] == 1
    graph.pause()
