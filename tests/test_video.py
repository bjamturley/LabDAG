from __future__ import annotations

import math
import pathlib
import time

import av
import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtMultimedia import QMediaPlayer, QVideoFrame
from PyQt6.QtTest import QTest

from labdag.graph import Graph
from labdag.media.images import Image
from labdag.media.video import GraphicsType
from labdag.media.video import ImageBuffer as Snapshot
from labdag.media.video import Video as Clip
from labdag.node import Node
from labdag.plugins.default.media import ImageBuffer, Video
from labdag.plugins.default.outputs import SaveVideo
from labdag.plugins.default.system.camera import Camera
from labdag.ui.scene import WakeSignal


def frame(level: int, width: int = 64) -> Image:
    image = Image(width, 48, QImage.Format.Format_RGB32)
    image.fill(QColor(level, level, level))
    return image


def buffered(node: ImageBuffer) -> Snapshot:
    """Returns the snapshot that an image buffer sent last."""
    snapshot = node.sent["out"]
    assert isinstance(snapshot, Snapshot)
    return snapshot


def test_graphics_dialog_lists_images_and_videos_in_its_first_filter():
    first = GraphicsType.file_filter.split(";;")[0]
    assert "*.png" in first
    assert "*.mp4" in first


def test_image_buffer_retains_independent_frames_and_resizes():
    errors = []
    graph = Graph(failed=errors.append)
    buffer = graph.add(ImageBuffer)
    buffer.capacity = 2
    graph.play()
    original = frame(10)
    buffer.image = original
    graph.flush()
    snapshot = buffered(buffer)
    original.fill(QColor("white"))
    for level in (20, 30):
        buffer.image = frame(level)
        graph.flush()
    assert [image.pixelColor(0, 0).red() for image in buffered(buffer).frames] == [20, 30]
    assert len(snapshot.frames) == 1
    assert snapshot.frames[0].pixelColor(0, 0).red() == 10
    buffer.capacity = 1
    buffer.fps = 12.5
    graph.flush()
    assert buffered(buffer).frames == (frame(30),)
    assert buffered(buffer).fps == 12.5
    graph.pause()
    graph.play()
    buffer.capacity = 3
    graph.flush()
    assert buffered(buffer).frames == (frame(30),)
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
    assert "empty" in errors[-1]
    assert buffered(buffer).frames == (frame(30),)
    buffer.clear = True
    graph.flush()
    assert buffered(buffer).frames == ()
    graph.pause()


@pytest.mark.usefixtures("app")
def test_video_plays_buffer_snapshots_loops_and_tracks_live_frames():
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

    def changed(node: Node, port: str) -> None:
        if node is relay and port == "out":
            seen.append(node.sent[port])

    graph.changed = changed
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
    assert seen[-1].image == frame(60)
    assert seen[-1].position == 0
    buffer.clear = True
    graph.flush()
    assert seen[-1] is None
    assert not errors
    graph.pause()


@pytest.mark.usefixtures("app")
def test_video_reads_the_pixels_of_the_newest_frame_alone(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(QMediaPlayer, "play", lambda _self: None)
    monkeypatch.setattr(QMediaPlayer, "setSource", lambda _self, _source: None)
    read = []
    to_image = QVideoFrame.toImage

    def read_image(video_frame: QVideoFrame) -> QImage:
        read.append(video_frame)
        return to_image(video_frame)

    monkeypatch.setattr(QVideoFrame, "toImage", read_image)
    graph = Graph(failed=pytest.fail)
    video = graph.add(Video)
    sent = []

    def changed(node: Node, port: str) -> None:
        if port == "out":
            sent.append(node.sent[port])

    graph.changed = changed
    graph.play()
    video.value = Clip(tmp_path / "clip.mp4")
    graph.flush()
    for level in (10, 20, 30):
        video.capture(QVideoFrame(frame(level)))
    assert not read
    graph.flush()
    assert len(read) == 1
    assert [clip.image for clip in sent] == [frame(30)]
    video.capture(QVideoFrame(frame(40)))
    graph.flush()
    assert len(read) == 2
    assert [clip.image for clip in sent] == [frame(30), frame(40)]
    graph.pause()
    assert video.arrived is None


@pytest.mark.usefixtures("app")
def test_save_video_records_new_buffer_frames_and_restarts_on_overwrite(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    buffer, save = graph.add(ImageBuffer), graph.add(SaveVideo)
    graph.connect(buffer, "out", save, "frames")
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    save.path = str(first)
    buffer.capacity, buffer.fps = 3, 12.5
    graph.play()

    def record(level: int) -> None:
        buffer.image = frame(level)
        graph.flush()

    for level in (0, 50, 100, 150):
        record(level)
    save.overwrite = True
    graph.flush()
    record(200)
    graph.pause()
    assert not errors
    assert first.read_bytes()[4:8] == b"ftyp"
    check_clip(first, [50, 100, 150, 200], 12.5)
    save.path = str(second)
    graph.play()
    record(250)
    graph.pause()
    assert not errors
    check_clip(second, [250], 12.5)


def check_clip(path: pathlib.Path, levels: list, fps: float):
    with av.open(str(path)) as recording:
        frames = list(recording.decode(video=0))
    assert [int(decoded.to_ndarray(format="rgb24")[0, 0, 0]) for decoded in frames] == pytest.approx(levels, abs=3)
    assert [decoded.time for decoded in frames] == pytest.approx(
        [index / fps for index in range(len(levels))], abs=min(0.002, 0.25 / fps)
    )


@pytest.mark.usefixtures("app")
def test_video_plays_a_file_at_its_recorded_frame_rate(tmp_path: pathlib.Path):
    path = tmp_path / "levels.mp4"
    levels = [30, 120, 210]
    with av.open(str(path), "w") as recording:
        stream = recording.add_stream("mpeg4", rate=2)
        stream.width, stream.height = 64, 48
        for level in levels:
            pixels = np.full((48, 64, 3), level, dtype=np.uint8)
            recording.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        recording.mux(stream.encode())

    wake = WakeSignal()
    graph = Graph(wake=wake.requested.emit, failed=pytest.fail)
    wake.requested.connect(graph.flush, Qt.ConnectionType.QueuedConnection)
    video = graph.add(Video)
    frames = []

    def changed(_node: Node, port: str) -> None:
        if port == "out":
            frames.append(video.sent[port])

    graph.changed = changed
    graph.set_file(video, "value", str(path))
    graph.play()
    try:
        graph.flush()
        deadline = time.monotonic() + 6
        player = video.player
        assert player is not None
        while player.mediaStatus() != QMediaPlayer.MediaStatus.EndOfMedia:
            assert time.monotonic() < deadline
            QTest.qWait(10)
        graph.flush()
        assert [clip.image.pixelColor(0, 0).red() for clip in frames] == pytest.approx(levels, abs=3)
        assert [clip.position for clip in frames] == pytest.approx([0, 0.5, 1], abs=0.002)
    finally:
        graph.close()


@pytest.mark.usefixtures("app")
def test_save_video_writes_mpeg4_at_high_frame_rates(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Camera, "start", lambda _self: None)
    errors = []
    graph = Graph(failed=errors.append)
    camera, save = graph.add(Camera), graph.add(SaveVideo)
    graph.connect(camera, "out", save, "frames")
    path = tmp_path / "fast.mp4"
    save.path, save.format, save.fps = str(path), "MPEG-4", math.inf
    graph.play()
    camera.capture(QVideoFrame(frame(0)))
    graph.flush()
    assert "finite" in errors.pop()
    save.fps = 2000
    for level in (0, 120, 240):
        camera.capture(QVideoFrame(frame(level)))
        graph.flush()
    save.format = "H.264"
    camera.capture(QVideoFrame(frame(60)))
    graph.flush()
    assert "change the format" in errors.pop()
    graph.pause()
    assert not errors
    assert b"mp4v" in path.read_bytes()
    check_clip(path, [0, 120, 240], 2000)


@pytest.mark.usefixtures("app")
def test_save_video_keeps_an_existing_file_on_empty_or_mixed_size_input(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    buffer, save = graph.add(ImageBuffer), graph.add(SaveVideo)
    graph.connect(buffer, "out", save, "frames")
    path = tmp_path / "previous.mp4"
    path.write_bytes(b"previous")
    save.path = str(path)
    graph.play()
    buffer.clear = True
    graph.flush()
    save.overwrite = True
    graph.flush()
    assert "empty" in errors[-1]
    save.overwrite = False
    for width in (64, 32):
        buffer.image = frame(0, width)
        graph.flush()
        assert "Turn on overwrite" in errors[-1]
    save.overwrite = True
    graph.flush()
    assert "same dimensions" in errors[-1]
    graph.pause()
    assert path.read_bytes() == b"previous"


@pytest.mark.usefixtures("app")
def test_camera_records_directly_until_path_change_or_disconnect(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(Camera, "start", lambda _self: None)
    errors = []
    graph = Graph(failed=errors.append)
    camera, save = graph.add(Camera), graph.add(SaveVideo)
    graph.connect(camera, "out", save, "frames")
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    save.path, save.fps = str(first), 20
    graph.play()
    levels = list(range(15, 225, 15))
    for level in levels:
        camera.capture(QVideoFrame(frame(level)))
        graph.flush()
    save.path = str(second)
    graph.flush()
    assert first.exists()
    assert not second.exists()
    camera.capture(QVideoFrame(frame(240)))
    graph.flush()
    graph.disconnect(camera, "out", save, "frames")
    graph.flush()
    assert second.exists()
    graph.pause()
    assert not errors
    check_clip(first, levels, 20)
    check_clip(second, [240], 20)
