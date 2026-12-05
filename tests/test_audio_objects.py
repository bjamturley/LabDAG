import pickle
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from labdag.audio import Audio, AudioType
from labdag.graph import Graph
from labdag.plugins.default.objects import Audio as AudioNode


@pytest.mark.parametrize("channels", [1, 2])
def test_audio_file_preserves_samples_rate_and_channels(tmp_path, channels):
    samples = np.linspace(-1, 1, 8, dtype=np.float32)
    if channels == 2:
        samples = np.column_stack((samples, -samples))
    path = tmp_path / "clip.wav"
    sf.write(path, samples, 32000, subtype="FLOAT")
    clip = AudioType.load_file(str(path))
    assert clip.sample_rate == 32000
    np.testing.assert_array_equal(clip.samples, samples, strict=True)
    restored = pickle.loads(pickle.dumps(clip))
    assert restored.sample_rate == clip.sample_rate
    np.testing.assert_array_equal(restored.samples, samples, strict=True)


def test_audio_object_passes_typed_clips_and_applies_rate_to_arrays():
    graph = Graph()
    source = graph.add(AudioNode)
    receiver = graph.add(AudioNode)
    graph.connect(source, "out", receiver, "value")
    source.sample_rate = 8000
    source.value = np.array([[0, 0.5], [0.75, -0.5]], np.float32)
    graph.play()
    graph.flush()
    clip = receiver.sent["out"]
    assert clip is source.sent["out"] and clip.sample_rate == 8000
    np.testing.assert_array_equal(clip.samples, source.value)
    preview = Mock()
    preview.width.return_value = 256
    receiver.draw(preview)
    [(_, times)], levels = preview.plot.call_args.args
    np.testing.assert_array_equal(times, [0, 1 / 8000])
    np.testing.assert_array_equal(levels, [0, 0.75])
    stored = Audio(np.zeros(2, np.float32), 24000)
    source.value = stored
    graph.flush()
    assert receiver.sent["out"] is stored
    source.sample_rate = 44100
    graph.flush()
    assert source.sent["out"] is stored and stored.sample_rate == 24000
    graph.disconnect(source, "out", receiver, "value")
    graph.flush()
    assert receiver.sent["out"] is None
    receiver.draw(preview)
    assert preview.plot.call_args.args[1].size == 0
    graph.pause()


def test_audio_object_restores_file_after_save_and_disconnect(tmp_path):
    path = tmp_path / "source.wav"
    sf.write(path, np.array([0.5, -0.25]), 22050, subtype="FLOAT")
    graph = Graph()
    source = graph.add(AudioNode)
    receiver = graph.add(AudioNode)
    graph.set_file(receiver, "value", str(path))
    graph.connect(source, "out", receiver, "value")
    saved = graph.dump()
    graph = Graph()
    source, receiver = graph.load(saved, [AudioNode])
    graph.play()
    source.value = np.ones(3, np.float32)
    graph.flush()
    assert receiver.sent["out"].sample_rate == 48000
    graph.disconnect(source, "out", receiver, "value")
    graph.flush()
    assert receiver.sent["out"].sample_rate == 22050
    np.testing.assert_array_equal(receiver.sent["out"].samples, [0.5, -0.25])
    graph.set_file(receiver, "value", "")
    graph.flush()
    assert receiver.sent["out"] is None
    graph.pause()
