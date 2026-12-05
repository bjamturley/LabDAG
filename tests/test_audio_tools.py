import sys
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from labdag.audio import Audio, AudioType
from labdag.graph import Graph
from labdag.plugins.default import audio
from labdag.plugins.default.system.recording import Microphone


def process(kind, sound, **settings):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(kind)
    for port, value in settings.items():
        graph.send(node, port, value)
    node.sound = np.asarray(sound, dtype=np.float32)
    graph.play()
    graph.flush()
    assert errors == []
    assert set(node.outputs) == {"out"} and graph.resolve(node, "out") == AudioType
    return node.sent["out"].samples


def test_gain():
    np.testing.assert_allclose(process(audio.Gain, [-2, 1], decibels=-6.0206), [-1, 0.5])


def test_mix_pads_and_weights_tracks():
    graph = Graph()
    node = graph.add(audio.Mix)
    graph.push(node, "tracks")
    first, second = node.tracks
    first.sound = np.array([0, 1, 2], np.float32)
    second.sound = np.array([0.25, 0.5], np.float32)
    second.gain = 2
    graph.play()
    graph.flush()
    np.testing.assert_array_equal(
        node.sent["out"].samples, np.array([0.5, 2, 2], np.float32), strict=True
    )
    second.sound = np.array([[0.25, 0.5], [0.5, 0.25]], np.float32)
    graph.flush()
    np.testing.assert_array_equal(node.sent["out"].samples, [[0.5, 1], [2, 1.5], [2, 2]])


def test_resample_handles_nyquist_and_odd_lengths():
    expanded = process(audio.Resample, [1, -1, 1, -1], input_rate=4, output_rate=8)
    np.testing.assert_allclose(expanded, [1, 0, -1, 0, 1, 0, -1, 0])
    reduced = process(audio.Resample, expanded, input_rate=8, output_rate=4)
    np.testing.assert_allclose(reduced, [1, -1, 1, -1])
    tone = np.cos(2 * np.pi * np.arange(9) / 9)
    np.testing.assert_allclose(
        process(audio.Resample, tone, input_rate=9, output_rate=7),
        np.cos(2 * np.pi * np.arange(7) / 7),
        atol=1e-6,
    )


def test_frequency_filter():
    times = np.arange(64) / 64
    bass, treble = np.cos(2 * np.pi * 4 * times), np.sin(2 * np.pi * 12 * times)
    for mode, expected in (("Low pass", bass), ("High pass", treble)):
        filtered = process(
            audio.FrequencyFilter, bass + treble, sample_rate=64, cutoff=8, mode=mode
        )
        np.testing.assert_allclose(filtered, expected, atol=1e-6)


def test_multichannel_transforms_keep_channels_independent():
    n = np.arange(16)
    stereo = np.column_stack([np.ones(16), (-1) ** n])
    filtered = process(audio.FrequencyFilter, stereo, sample_rate=16, cutoff=0)
    np.testing.assert_allclose(filtered, np.column_stack([np.ones(16), np.zeros(16)]))
    downsampled = process(audio.Resample, stereo, input_rate=16, output_rate=8)
    np.testing.assert_allclose(downsampled, np.column_stack([np.ones(8), np.zeros(8)]))


@pytest.mark.parametrize("kind", (audio.Resample, audio.FrequencyFilter))
def test_transforms_accept_empty_arrays(kind):
    assert process(kind, []).size == 0


def test_audio_rejects_non_audio_shapes_and_invalid_rates():
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(audio.Resample)
    node.sound = np.ones((2, 2, 2))
    graph.play()
    graph.flush()
    assert errors == [
        "Resample: Audio requires real samples in a mono or frames-by-channels array."
    ]
    node.input_rate = 0
    node.sound = np.ones(2)
    graph.flush()
    assert errors[-1] == "Resample: Sample rate must be positive and finite."


def test_audio_pipeline_keeps_channels_and_rates_until_convert(tmp_path):
    import soundfile as sf

    from labdag.plugins.default.functions import Convert
    from labdag.plugins.default.objects import Audio as AudioNode

    path = tmp_path / "source.wav"
    data = np.array([[0.5, -0.5], [1, -1], [0.25, -0.25], [0, 0]], dtype=np.float32)
    sf.write(path, data, 8000, subtype="FLOAT")
    graph = Graph()
    source, gain, resample, convert = (
        graph.add(cls) for cls in (AudioNode, audio.Gain, audio.Resample, Convert)
    )
    graph.set_file(source, "value", str(path))
    resample.output_rate = 16000
    graph.connect(source, "out", gain, "sound")
    graph.connect(gain, "out", resample, "sound")
    graph.connect(resample, "out", convert, "value")
    convert.to = "Array"
    graph.play()
    graph.flush()
    for node in (source, gain, resample):
        assert set(node.outputs) == {"out"}
        assert graph.resolve(node, "out") == AudioType
    assert gain.sent["out"].sample_rate == 8000
    clip = resample.sent["out"]
    assert clip.sample_rate == 16000 and convert.sent["out"] is clip.samples
    np.testing.assert_allclose(convert.sent["out"][::2], data, atol=1e-6)


def test_mix_accepts_arrays_with_clips_and_detects_conflicting_rates():
    errors = []
    graph = Graph(failed=errors.append)
    mix = graph.add(audio.Mix)
    graph.push(mix, "tracks")
    first, second = mix.tracks
    first.sound = Audio(np.array([0.25, 0.5]), 16000)
    second.sound = np.array([0.5, -0.25])
    graph.play()
    graph.flush()
    assert set(mix.outputs) == {"out"}
    assert graph.resolve(mix, "out") == AudioType
    assert mix.sent["out"].sample_rate == 16000
    np.testing.assert_array_equal(mix.sent["out"].samples, [0.75, 0.25])
    first.sound = Audio(np.array([[0.25, 0.5], [0.5, -0.25]]), 16000)
    second.sound = np.array([[0.5], [-0.25]])
    graph.flush()
    np.testing.assert_array_equal(mix.sent["out"].samples, [[0.75, 1.0], [0.25, -0.5]])
    second.sound = Audio(np.ones(2), 8000)
    graph.flush()
    assert len(errors) == 1 and "same sample rate" in errors[0]


def test_microphone_reports_overflow_without_blocking_capture(monkeypatch):
    driver = Mock()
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
        np.testing.assert_array_equal(mic.sent["out"], samples[:, 0])
        assert errors == [
            "Microphone: The graph backlog dropped 16 samples. "
            "The input device dropped audio samples during capture."
        ]
        # A full graph can contain only work from other nodes when capture stops.
        graph.queue(lambda: None)
        capture(samples, 8, None, None)
        graph.pause()
        assert errors[1:] == ["Microphone: The graph backlog dropped 8 samples."]
    finally:
        graph.pause()
        worker.join(1)
