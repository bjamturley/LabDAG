import time

import pytest
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtMultimedia import QMediaPlayer, QVideoFrame
from PyQt6.QtTest import QTest

from labdag.graph import Graph
from labdag.images import Image
from labdag.plugins.default.objects import ImageBuffer, Video
from labdag.plugins.default.outputs import SaveVideo
from labdag.plugins.default.system.camera import Camera


def frame(level, width=32):
    image = Image(width, 24, QImage.Format.Format_RGB32)
    image.fill(QColor(level, level, level))
    return image


def test_image_buffer_retains_independent_frames_and_resizes():
    errors = []
    graph = Graph(failed=errors.append)
    buffer = graph.add(ImageBuffer)
    buffer.capacity = 2
    graph.play()
    original = frame(10)
    buffer.image = original
    graph.flush()
    snapshot = buffer.sent["out"]
    original.fill(QColor("white"))
    for level in (20, 30):
        buffer.image = frame(level)
        graph.flush()
    assert [f.pixelColor(0, 0).red() for f in buffer.sent["out"].frames] == [20, 30]
    assert len(snapshot.frames) == 1 and snapshot.frames[0].pixelColor(0, 0).red() == 10
    buffer.capacity = 1
    buffer.fps = 12.5
    graph.flush()
    assert buffer.sent["out"].frames == (frame(30),)
    assert buffer.sent["out"].fps == 12.5
    graph.pause()
    graph.play()
    buffer.capacity = 3
    graph.flush()
    assert buffer.sent["out"].frames == (frame(30),)
    assert not errors
    buffer.capacity = 1.5
    graph.flush()
    assert "Capacity" in errors[-1]
    buffer.capacity = 2
    buffer.fps = 0
    graph.flush()
    assert "Frame rate" in errors[-1]
    buffer.fps = 30
    buffer.image = Image()
    graph.flush()
    assert "empty" in errors[-1] and buffer.sent["out"].frames == (frame(30),)
    buffer.clear = True
    graph.flush()
    assert buffer.sent["out"].frames == ()
    graph.pause()


def test_video_plays_buffer_snapshots_loops_and_tracks_live_frames(app):
    errors = []
    graph = Graph(failed=errors.append)
    buffer, video, relay = graph.add(ImageBuffer), graph.add(Video), graph.add(Video)
    graph.connect(video, "out", relay, "value")
    buffer.capacity, buffer.fps = 2, 20
    graph.play()
    for level in (10, 20, 30):
        buffer.image = frame(level)
        graph.flush()
    seen = []
    graph.changed = lambda node, port: (
        seen.append(node.sent[port]) if node is relay and port == "out" else None
    )
    graph.connect(buffer, "out", video, "value")
    video.loop = True
    graph.flush()
    deadline = time.monotonic() + 3
    while len(seen) < 3 and time.monotonic() < deadline:
        QTest.qWait(10)
        graph.flush()
    assert [clip.image for clip in seen[:3]] == [frame(20), frame(30), frame(20)]
    assert [clip.position for clip in seen[:3]] == pytest.approx([0, 0.05, 0])
    video.loop = False
    buffer.image = frame(40)
    graph.flush()
    deadline = time.monotonic() + 3
    while seen[-1].image != frame(40) and time.monotonic() < deadline:
        QTest.qWait(10)
        graph.flush()
    for level in (50, 60):
        buffer.image = frame(level)
        graph.flush()
    assert [clip.image for clip in seen[-3:]] == [frame(40), frame(50), frame(60)]
    buffer.capacity = 1
    graph.flush()
    assert seen[-1].image == frame(60) and seen[-1].position == 0
    buffer.clear = True
    graph.flush()
    assert seen[-1] is None and not errors
    graph.pause()


def test_save_video_snapshots_the_window_and_writes_playable_mp4(app, tmp_path):
    errors = []
    graph = Graph(failed=errors.append)
    buffer, save = graph.add(ImageBuffer), graph.add(SaveVideo)
    graph.connect(buffer, "out", save, "buffer")
    path = tmp_path / "clip.mp4"
    save.path = str(path)
    buffer.capacity, buffer.fps = 3, 12.5
    graph.play()
    for level in (0, 60, 120, 180):
        buffer.image = frame(level)
        graph.flush()
    assert not path.exists()
    save.save = True
    buffer.image = frame(240)
    graph.flush()
    graph.pause()
    graph.flush()
    assert not errors
    assert path.read_bytes()[4:8] == b"ftyp"
    check_clip(path, [60, 120, 180], 12.5)


def check_clip(path, levels, fps):
    errors = []
    graph = Graph(failed=errors.append)
    video = graph.add(Video)
    frames = []
    graph.changed = lambda node, port: frames.append(video.sent[port]) if port == "out" else None
    graph.set_file(video, "value", str(path))
    graph.play()
    try:
        graph.flush()
        deadline = time.monotonic() + len(levels) / fps + 4
        while video.player.mediaStatus() != QMediaPlayer.MediaStatus.EndOfMedia:
            assert time.monotonic() < deadline, errors
            QTest.qWait(10)
            graph.flush()
        assert [v.image.pixelColor(0, 0).red() for v in frames] == pytest.approx(levels, abs=3)
        assert [v.position for v in frames] == pytest.approx(
            [index / fps for index in range(len(levels))], abs=0.002
        )
        assert not errors
    finally:
        graph.pause()


def test_save_video_keeps_the_destination_on_empty_or_mixed_size_input(app, tmp_path):
    errors = []
    graph = Graph(failed=errors.append)
    buffer, save = graph.add(ImageBuffer), graph.add(SaveVideo)
    graph.connect(buffer, "out", save, "buffer")
    path = tmp_path / "previous.mp4"
    path.write_bytes(b"previous")
    save.path = str(path)
    graph.play()
    save.save = True
    graph.flush()
    assert "empty" in errors[-1]
    buffer.image = frame(0)
    buffer.image = frame(255, width=16)
    save.save = False
    save.save = True
    graph.flush()
    graph.pause()
    graph.flush()
    assert "same dimensions" in errors[-1]
    assert path.read_bytes() == b"previous"


def test_camera_records_directly_until_path_change_or_disconnect(app, tmp_path, monkeypatch):
    monkeypatch.setattr(Camera, "start", lambda self: None)
    errors = []
    graph = Graph(failed=errors.append)
    camera, save = graph.add(Camera), graph.add(SaveVideo)
    graph.connect(camera, "out", save, "image")
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    save.path, save.fps = str(first), 20
    graph.play()
    levels = list(range(15, 225, 15))
    for level in levels:
        camera.capture(QVideoFrame(frame(level)))
        graph.flush()
    save.path = str(second)
    graph.flush()
    assert first.exists() and not second.exists()
    camera.capture(QVideoFrame(frame(240)))
    graph.flush()
    graph.disconnect(camera, "out", save, "image")
    graph.flush()
    assert second.exists()
    graph.pause()
    assert not errors
    check_clip(first, levels, 20)
    check_clip(second, [240], 20)
