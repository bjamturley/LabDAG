from __future__ import annotations

import io
import pathlib
import pickle
import smtplib
import ssl
import sys
import threading
import time
from queue import Queue
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import soundfile as sf
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QApplication

from labdag.graph import Graph
from labdag.media.images import Image
from labdag.plugins.default._figure import SeriesPlot
from labdag.plugins.default.figures import BarPlot, Heatmap, Histogram, LinePlot, ScatterPlot
from labdag.plugins.default.outputs import Email, SaveAudio, SaveImage, SaveRaw, Speaker, Speakers
from labdag.plugins.default.system import DateStamp, DatetimeStamp, TimeStamp
from labdag.signals import Signal
from labdag.ui.chart import FigureView


def settle(graph: Graph):
    """Runs the graph until the worker threads handed over their results."""
    deadline = time.monotonic() + 30
    graph.flush()
    while any(node.background_jobs for node in graph.nodes):
        assert time.monotonic() < deadline, "Timed out waiting for a worker thread"
        time.sleep(0.002)
        graph.flush()


@pytest.mark.parametrize("port", [587, 465])
def test_email_sends_the_message_from_each_trigger(monkeypatch: pytest.MonkeyPatch, port: int):
    starttls, implicit = MagicMock(), MagicMock()
    monkeypatch.setattr(smtplib, "SMTP", starttls)
    monkeypatch.setattr(smtplib, "SMTP_SSL", implicit)
    connect = implicit if port == 465 else starttls
    smtp = connect.return_value.__enter__.return_value
    deliveries = Queue()
    smtp.send_message.side_effect = deliveries.put

    graph = Graph()
    node = graph.add(Email)
    assert node.port == 587
    node.host, node.port, node.sender = "mail.example.org", port, "lab@example.org"
    node.username, node.password = "lab", "first"
    graph.play()
    try:
        node.to, node.subject, node.body = "one@example.org", "Trial 1", "Ready"
        graph.flush()
        starttls.assert_not_called()
        implicit.assert_not_called()
        node.send = True
        node.send = False
        node.host, node.sender = "other.example.org", "alerts@example.org"
        node.username, node.password = "alerts", "second"
        node.to, node.subject, node.body = "two@example.org", "Trial 2", "Done\n24 °C"
        node.send = True
        graph.flush()

        messages = [deliveries.get(timeout=5) for _ in range(2)]
        assert [(str(message["To"]), str(message["Subject"]), message.get_content()) for message in messages] == [
            ("one@example.org", "Trial 1", "Ready\n"),
            ("two@example.org", "Trial 2", "Done\n24 °C\n"),
        ]
        assert [str(message["From"]) for message in messages] == ["lab@example.org", "alerts@example.org"]
        assert [call.args for call in connect.call_args_list] == [
            ("mail.example.org", port),
            ("other.example.org", port),
        ]
        if port == 465:
            assert connect.call_args.kwargs["context"].verify_mode == ssl.CERT_REQUIRED
            smtp.starttls.assert_not_called()
        else:
            assert smtp.starttls.call_args.kwargs["context"].verify_mode == ssl.CERT_REQUIRED
        assert [call.args for call in smtp.login.call_args_list] == [
            ("lab", "first"),
            ("alerts", "second"),
        ]
    finally:
        graph.pause()


def test_email_credentials_round_trip_with_the_canvas_and_selection():
    graph = Graph()
    email = graph.add(Email)
    email.username, email.password = "lab", "test-password"
    graph.flush()
    for saved in (graph.dump(), graph.dump([email])):
        (restored,) = Graph().load(saved, [Email])
        assert isinstance(restored, Email)
        assert (restored.username, restored.password) == ("lab", "test-password")


def test_email_reports_tls_failure_before_login_or_delivery(monkeypatch: pytest.MonkeyPatch):
    connect = MagicMock()
    monkeypatch.setattr(smtplib, "SMTP", connect)
    smtp = connect.return_value.__enter__.return_value
    smtp.starttls.side_effect = smtplib.SMTPNotSupportedError("Server declined STARTTLS")
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(Email)
    node.host, node.sender = "mail.example.org", "lab@example.org"
    node.username, node.password = "lab", "secret"
    graph.play()
    try:
        node.to, node.send = "one@example.org", True
        deadline = time.monotonic() + 5
        while not errors and time.monotonic() < deadline:
            graph.flush()
            time.sleep(0.005)
        assert errors == ["Email: Server declined STARTTLS"]
        smtp.login.assert_not_called()
        smtp.send_message.assert_not_called()
    finally:
        graph.pause()


@pytest.mark.parametrize("file_format", ["WAV", "FLAC", "OGG"])
def test_save_audio_records_successive_blocks_with_channels_and_rate(tmp_path: pathlib.Path, file_format: str):
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveAudio)
    path = tmp_path / f"clip.{file_format.lower()}"
    save.path, save.format, save.sample_rate = str(path), file_format, 24000
    graph.play()
    graph.flush()
    assert not path.exists()
    audio = np.linspace(-0.5, 0.5, 2400)
    stereo = np.column_stack((audio, -audio))
    for block in np.array_split(stereo, 3):
        save.sound = block
        graph.flush()
    graph.pause()
    assert save.file is None
    assert save.encoder is None
    graph.play()
    graph.flush()
    graph.pause()
    assert not errors
    restored, rate = sf.read(path, always_2d=True)
    assert sf.info(path).format == file_format
    assert rate == 24000
    assert restored.shape == stereo.shape
    if file_format == "OGG":
        assert np.sqrt(np.mean((restored - stereo) ** 2)) < 0.03
    else:
        np.testing.assert_allclose(restored, stereo, atol=1 / 32768)


def test_save_audio_preserves_the_recording_when_settings_conflict(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveAudio)
    path = tmp_path / "mono.wav"
    save.path = str(path)
    graph.play()
    save.sound = np.zeros(3)
    graph.flush()
    save.sound = np.zeros((2, 2))
    graph.flush()
    assert "channel count" in errors[-1]
    other = tmp_path / "stereo.wav"
    save.path = str(other)
    graph.flush()
    assert not other.exists()
    save.sound = np.zeros((2, 2))
    graph.flush()
    graph.pause()
    assert (sf.info(path).frames, sf.info(path).channels) == (3, 1)
    assert (sf.info(other).frames, sf.info(other).channels) == (2, 2)


def test_save_audio_preserves_the_destination_if_the_encoder_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveAudio)
    path = tmp_path / "previous.wav"
    path.write_bytes(b"previous")
    save.path = str(path)

    def fail(file: io.FileIO, *_args: object, **_kwargs: object):
        file.write(b"partial")
        raise RuntimeError("Unsupported format settings")

    monkeypatch.setattr(sf, "SoundFile", fail)
    graph.play()
    save.sound = np.ones(10)
    graph.flush()
    graph.pause()
    assert errors == ["SaveAudio: Unsupported format settings"]
    assert path.read_bytes() == b"previous"


def test_uploaded_audio_keeps_its_rate_and_channels_in_save_and_playback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    driver = Mock()
    driver.default.hostapi, driver.default.device = 0, (0, 0)
    driver.query_devices.return_value = [{"name": "Stereo", "hostapi": 0, "max_output_channels": 2}]
    monkeypatch.setitem(sys.modules, "sounddevice", driver)
    path = tmp_path / "stereo.wav"
    samples = np.array([[0.25, -0.25], [0.5, -0.5]], dtype=np.float32)
    sf.write(path, samples, 24000, subtype="FLOAT")
    graph = Graph()
    save, speakers = graph.add(SaveAudio), graph.add(Speakers)
    copy = str(tmp_path / "copy.wav")
    save.path = copy
    for node in (save, speakers):
        graph.set_file(node, "sound", str(path))
    graph.play()
    graph.flush()
    stream = driver.OutputStream.call_args.kwargs
    assert stream["channels"] == 2
    assert stream["samplerate"] == 48000
    played = np.empty((4, 2), np.float32)
    stream["callback"](played, len(played), None, None)
    np.testing.assert_array_equal(played[::2], samples)
    np.testing.assert_array_equal(played[1::2], [samples.mean(axis=0), samples[-1]])
    graph.pause()
    saved, hz = sf.read(copy)
    assert hz == 24000
    np.testing.assert_array_equal(saved, samples)


def test_speaker_renders_slow_audio_in_device_blocks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "sounddevice", Mock())
    speaker = Speaker(0, 1)
    speaker.queue(Signal(np.array([0.0, 1.0]), 1))
    speaker.queue(np.array([-1], np.float32))
    assert speaker.queued[0][0].shape == (2, 1)
    first = np.empty((48001, 1), np.float32)
    speaker.play(first, len(first), None, None)
    np.testing.assert_allclose(first[[0, 12000, 24000, 48000], 0], [0.0, 0.25, 0.5, 1.0])
    last = np.empty((48002, 1), np.float32)
    speaker.play(last, len(last), None, None)
    np.testing.assert_array_equal(last[:47999], 1)
    np.testing.assert_array_equal(last[47999:, 0], [-1, 0, 0])


@pytest.mark.parametrize(("file_format", "signature"), [("PNG", b"\x89PNG"), ("JPEG", b"\xff\xd8"), ("BMP", b"BM")])
def test_save_image_writes_the_latest_frame_in_the_chosen_format(
    tmp_path: pathlib.Path, file_format: str, signature: bytes
):
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveImage)
    path = tmp_path / "capture"
    save.path, save.format = str(path), file_format
    graph.play()
    graph.flush()
    assert not path.exists()
    for color in ("red", "blue"):
        image = Image(8, 4, QImage.Format.Format_RGB32)
        image.fill(QColor(color))
        save.image = image
        graph.flush()
    graph.pause()
    assert not errors
    assert path.read_bytes().startswith(signature)
    restored = QImage(str(path))
    assert restored.size() == image.size()
    assert restored.pixelColor(0, 0).blue() > 245
    previous = path.read_bytes()
    graph.play()
    save.image = Image()
    graph.flush()
    graph.pause()
    assert errors
    assert path.read_bytes() == previous


def test_save_image_writes_on_its_worker_and_a_pause_writes_the_rest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveImage)
    started, release = threading.Event(), threading.Event()
    writes = []
    write = SaveImage.write

    def hold(image: QImage, path: str, file_format: str):
        writes.append((image.pixelColor(0, 0).name(), pathlib.Path(path).name, threading.current_thread().name))
        started.set()
        release.wait(5)
        write(image, path, file_format)

    monkeypatch.setattr(SaveImage, "write", staticmethod(hold))
    graph.play()
    for color, name in (("red", "a.png"), ("lime", "a.png"), ("blue", "a.png"), ("white", "b.png")):
        image = Image(4, 2, QImage.Format.Format_RGB32)
        image.fill(QColor(color))
        save.path, save.image = str(tmp_path / name), image
        graph.flush()
        assert started.wait(5)
    # The first write holds the worker thread. Blue takes the place of lime, which waits for a.png.
    worker = writes[0][2]
    assert worker != threading.current_thread().name
    assert writes == [("#ff0000", "a.png", worker)]
    release.set()
    graph.pause()
    main = threading.current_thread().name
    assert writes[1:] == [("#0000ff", "a.png", main), ("#ffffff", "b.png", main)]
    assert QImage(str(tmp_path / "a.png")).pixelColor(0, 0).name() == "#0000ff"
    assert QImage(str(tmp_path / "b.png")).pixelColor(0, 0).name() == "#ffffff"
    assert not errors


@pytest.fixture
def marks(monkeypatch: pytest.MonkeyPatch) -> dict[str, QPointF]:
    positions: dict[str, QPointF] = {}
    draw_text = QPainter.drawText

    def record(painter: QPainter, rect: QRectF, flags: Qt.AlignmentFlag, label: str):
        positions[label] = rect.center()
        draw_text(painter, rect, flags, label)

    monkeypatch.setattr(QPainter, "drawText", record)
    return positions


def preview_image(preview: FigureView) -> QImage:
    """Renders at the plot's logical size regardless of the screen's pixel density."""
    image = QImage(preview.size(), QImage.Format.Format_RGB32)
    preview.render(image)
    return image


@pytest.mark.parametrize("kind", [LinePlot, BarPlot, ScatterPlot])
@pytest.mark.usefixtures("app")
def test_plot_draws_both_series_on_one_scale(marks: dict, kind: type[SeriesPlot]):
    graph = Graph()
    plot = graph.add(kind)
    graph.push(plot, "series")
    first, second = plot.series
    first.label, first.y = "Control", np.array([1, 2, np.nan, 2])
    second.label, second.y = "Trial", np.array([3, 4])
    graph.send(plot, "axes.0.x", [10, 20, 30, 40])
    graph.play()
    graph.flush()
    assert {"Control", "Trial", "1", "4"} <= marks.keys()
    image = plot.sent["image"]
    assert isinstance(image, Image)
    preview = plot.make_figure()
    preview.resize(image.size())
    plot.draw(preview)
    assert preview_image(preview) == image

    # Both colors occur below the legend, inside the plot.
    colors = {image.pixelColor(x, y).name() for y in range(30, 196) for x in range(50, 290)}
    for series in plot.read_series():
        assert series.color.name() in colors
    assert len({series.color.name() for series in plot.read_series()}) == 2
    graph.pop(plot, "series", 0)
    marks.clear()
    graph.flush()
    assert "Control" not in marks
    assert plot.sent["image"] != image
    graph.send(plot, "clear", value=True)
    graph.flush()
    assert plot.sent["image"] is None
    second.y = np.array([5, 6])
    graph.flush()
    assert isinstance(plot.sent["image"], Image)
    graph.pause()


@pytest.mark.usefixtures("app")
def test_histogram_counts_groups_with_shared_edges(marks: dict):
    graph = Graph()
    plot = graph.add(Histogram)
    graph.push(plot, "series")
    first, second = plot.series
    first.y = np.array([0, 0, 1, np.nan])
    second.y = np.array([1, 2, np.inf])
    plot.bins = 2
    graph.play()
    graph.flush()
    axes, groups, *_, edges = plot.read_plot()
    np.testing.assert_array_equal(edges, [0, 1, 2])
    np.testing.assert_array_equal(axes[0][1], [0.5, 1.5])
    np.testing.assert_array_equal(groups[0].values, [2, 1])
    np.testing.assert_array_equal(groups[1].values, [0, 2])
    assert {"Y 1", "Y 2"} <= marks.keys()
    image = plot.sent["image"]
    assert isinstance(image, Image)
    preview = plot.make_figure()
    preview.resize(image.size())
    plot.draw(preview)
    assert preview_image(preview) == image
    # The positive halves of the second bin share an edge.
    assert image.pixelColor(200, 165) == groups[0].color
    assert image.pixelColor(250, 165).name() == groups[1].color.name()

    first.y, second.y = np.array([np.nan]), np.array([7, 7])
    plot.bins = 1
    graph.flush()
    assert plot.read_plot()[1][0].values.tolist() == [2]
    second.y = np.array([])
    graph.flush()
    assert plot.sent["image"] is None
    graph.pause()


def test_heatmap_preserves_rows_columns_scale_and_missing_cells(app: QApplication, marks: dict):
    errors = []
    graph = Graph(failed=errors.append)
    plot = graph.add(Heatmap)
    plot.matrix = np.array([[0, 1, 2], [np.nan, 2, 0]])
    graph.play()
    graph.flush()
    image = plot.sent["image"]
    assert isinstance(image, Image)
    assert {"0", "2"} <= marks.keys()
    low, mid, high = (image.pixelColor(x, 60) for x in (30, 140, 235))
    assert len({color.name() for color in (low, mid, high)}) == 3
    assert image.pixelColor(140, 160) == high
    assert image.pixelColor(235, 160) == low
    assert image.pixelColor(30, 160) == app.palette().base().color()
    preview = plot.make_figure()
    preview.resize(image.size())
    plot.draw(preview)
    assert preview_image(preview) == image
    graph.send(plot, "clear", value=True)
    graph.flush()
    assert plot.sent["image"] is None
    plot.matrix = np.full((1, 2), 7)
    graph.flush()
    repainted = plot.sent["image"]
    assert isinstance(repainted, Image)
    assert repainted.pixelColor(30, 60) == mid
    plot.matrix = np.full((1, 2), np.inf)
    graph.flush()
    assert plot.sent["image"] is None
    assert not errors
    plot.matrix = np.arange(3)
    graph.flush()
    assert len(errors) == 1
    assert "two-dimensional" in str(errors[0])
    graph.pause()


@pytest.mark.parametrize("kind", [LinePlot, BarPlot, ScatterPlot])
@pytest.mark.usefixtures("app")
def test_plot_exports_aligned_x_axes_before_any_preview_opens(
    tmp_path: pathlib.Path, marks: dict, kind: type[SeriesPlot]
):
    graph = Graph()
    plot, save = graph.add(kind), graph.add(SaveImage)
    graph.push(plot, "axes")
    graph.send(plot, "axes.0.label", "s")
    graph.send(plot, "axes.0.x", [10, 70, 110])
    graph.send(plot, "axes.1.label", "ID")
    graph.send(plot, "axes.1.x", ["A", "B", "C"])
    plot.series[0].y = np.array([2, 5, 3])
    path = tmp_path / "plot.png"
    save.path = str(path)
    graph.connect(plot, "image", save, "image")
    graph.play()
    settle(graph)

    image = plot.sent["image"]
    assert isinstance(image, Image)
    assert QImage(str(path)) == image
    assert marks["s"].y() < marks["ID"].y()
    seconds, letters = plot.values["axes.0.x"], plot.values["axes.1.x"]
    assert isinstance(seconds, list)
    assert isinstance(letters, list)
    for number, letter in zip(seconds, letters, strict=True):
        assert marks[str(number)].x() == marks[letter].x()
        assert marks[str(number)].y() < marks[letter].y()
    fraction = (marks["B"].x() - marks["A"].x()) / (marks["C"].x() - marks["A"].x())
    assert fraction == pytest.approx(0.5 if kind is BarPlot else 0.6)

    preview = plot.make_figure()
    preview.resize(image.size())
    plot.draw(preview)
    assert preview_image(preview) == image
    preview.resize(500, 280)
    enlarged = preview_image(preview)
    settle(graph)
    assert save.image == enlarged == QImage(str(path))

    graph.move(plot, "axes", 1, 0)
    settle(graph)
    assert marks["ID"].y() < marks["s"].y()
    assert image != save.image == QImage(str(path))
    graph.pop(plot, "axes", 1)
    graph.flush()
    graph.push(plot, "axes")
    graph.flush()
    assert marks["0"].x() == marks["10"].x()
    assert marks["2"].x() == marks["110"].x()
    graph.pause()


@pytest.mark.parametrize("kind", [LinePlot, BarPlot, ScatterPlot])
@pytest.mark.usefixtures("app")
def test_plot_shares_numeric_x_positions_in_preview_and_output(marks: dict, kind: type[SeriesPlot]):
    graph = Graph()
    plot = graph.add(kind)
    graph.push(plot, "axes")
    graph.send(plot, "axes.0.x", [50, 150, 250])
    graph.send(plot, "axes.1.x", ["150.0", "250.0", "350.0"])
    plot.series[0].y = np.array([1, 3, 2])
    preview = plot.make_figure()
    preview.resize(600, 280)
    preview.grab()
    graph.play()
    graph.flush()
    assert marks["50"].x() == marks["150.0"].x()
    separate = plot.sent["image"]

    graph.send(plot, "share_scale", value=True)
    marks.clear()
    graph.flush()
    assert marks["150"].x() == marks["150.0"].x()
    assert marks["250"].x() == marks["250.0"].x() < marks["350.0"].x()
    plot.draw(preview)
    assert separate != plot.sent["image"] == preview_image(preview)

    graph.send(plot, "axes.1.x", ["350.0", np.nan])
    marks.clear()
    graph.flush()
    assert marks["250"].x() < marks["350.0"].x()
    assert "nan" not in marks
    graph.send(plot, "axes.1.x", ["A", "B", "C"])
    graph.flush()
    assert marks["B"].x() == marks["150"].x()
    graph.pop(plot, "axes", 1)
    graph.flush()
    single = plot.sent["image"]
    graph.send(plot, "share_scale", value=False)
    graph.flush()
    assert plot.sent["image"] == single
    graph.pause()


def test_save_raw_appends_standalone_records_of_different_types(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveRaw)
    path = tmp_path / "records.bin"
    save.path = str(path)
    graph.play()
    graph.flush()
    assert not path.exists()
    image = Image(4, 2, QImage.Format.Format_RGBA32FPx4)
    image.fill(QColor(1, 2, 3, 100))
    image.setText("subject", "test")
    stamps = [DateStamp.read("01.12.2026"), TimeStamp.read("16:13"), DatetimeStamp.read("12/01/2026 16:13")]
    array = np.arange(12, dtype=np.float32).reshape(4, 3)
    for value in [False, 0, "", b"\x00\xff", None, stamps, [image, array]]:
        save.value = value
        graph.flush()
    graph.pause()
    assert not errors
    with path.open("rb") as file:
        assert [pickle.load(file) for _ in range(5)] == [False, 0, "", b"\x00\xff", None]  # noqa: S301 - The test reads records it just wrote.
        restored = pickle.load(file)  # noqa: S301 - The test reads records it just wrote.
        assert restored == stamps
        assert list(map(str, restored)) == list(map(str, stamps))
        restored_image, restored_array = pickle.load(file)  # noqa: S301 - The test reads records it just wrote.
        assert isinstance(restored_image, Image)
        assert restored_image.format() == image.format()
        assert restored_image.text("subject") == "test"
        restored_bits, bits = restored_image.constBits(), image.constBits()
        assert restored_bits is not None
        assert bits is not None
        assert restored_bits.asstring(image.sizeInBytes()) == bits.asstring(image.sizeInBytes())
        assert restored_image.pixelColor(0, 0) == image.pixelColor(0, 0)
        np.testing.assert_array_equal(restored_array, array, strict=True)
        assert not file.read()
