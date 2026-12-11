from __future__ import annotations

import pathlib
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QComboBox, QLineEdit

from labdag.geometry import Box, Point, Shape
from labdag.graph import Graph
from labdag.media.images import Image, ImageView, read_pixels
from labdag.media.video import Video
from labdag.plugins import mouselite
from labdag.plugins.default.functions.graphics import Mask, Overlay
from labdag.plugins.default.media import Video as VideoNode
from labdag.plugins.mouselite import _worker
from labdag.ui.scene import Scene


def wait_for(graph: Graph, condition: Callable, seconds: int = 5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        graph.flush(should_limit_to_pending=True)
        if condition():
            return
        time.sleep(0.002)
    pytest.fail("Timed out waiting for MouseLite.")


def make_image(red: int) -> Image:
    rgb = np.full((60, 120, 3), (red, 23, 99), np.uint8)
    return Image.from_array(rgb)


class Pipeline:
    def __init__(self):
        self.calls = []
        self.resets = 0
        self.model = object()
        # The tracker sets the limit before each frame.
        self.top_k: int | None = None
        self.mask = np.ones((60, 120), bool)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def reset(self):
        self.resets += 1

    def process_frame(self, frame: np.ndarray, index: int) -> SimpleNamespace:
        blue, green, red = frame[0, 0]
        assert (blue, green) == (99, 23)
        self.calls.append((index, red, self.top_k))
        self.entered.set()
        assert self.release.wait(5)
        ids = {
            1: [4, 17, -1],
            2: [17, 4],
            3: [],
            4: [4],
            5: [0],
            6: [2],
            7: [-1],
            8: [2, -1],
        }.get(red, [4, 17])
        return SimpleNamespace(
            xyxy=np.array([[track_id + 1, 10, track_id + 5, 18] for track_id in ids]),
            tracker_id=ids,
            confidence=[0.88] * len(ids),
            mask=np.repeat(self.mask[None], len(ids), axis=0),
            data={
                "keypoints_xy": np.zeros((len(ids), 3, 2)),
                "keypoints_visible": np.ones((len(ids), 3), bool),
            },
        )

    def annotate(self, frame: np.ndarray, _detections: SimpleNamespace) -> np.ndarray:
        return frame.copy()


@pytest.fixture
def _local_worker(monkeypatch: pytest.MonkeyPatch):
    class Worker(_worker.Tracker):
        def __init__(self):
            super().__init__()
            self.closed = threading.Event()

        def stop(self):
            pass

        def close(self):
            self.closed.set()

    monkeypatch.setattr(mouselite, "InferenceWorker", Worker)


@pytest.fixture
def tracking(monkeypatch: pytest.MonkeyPatch, _local_worker: None):
    pipeline = Pipeline()
    loads, frames, errors = [], [], []

    def load(frame: mouselite.Frame, model: object | None, _report_status: Callable) -> Pipeline:
        loads.append((frame.model, frame.tracker, model))
        return pipeline

    monkeypatch.setattr(_worker, "load_pipeline", load)
    graph = Graph(failed=errors.append)
    node = graph.add(mouselite.MouseLite)
    graph.changed = lambda owner, port: (
        frames.append(dict(node.sent)) if owner is node and port == "annotated" else None
    )
    graph.play()
    graph.flush()
    try:
        yield graph, node, pipeline, loads, frames, errors
    finally:
        pipeline.release.set()
        graph.pause()


@pytest.mark.usefixtures("app")
def test_identity_follows_id_through_reordering_absence_and_rebinding(tracking: tuple):
    graph, node, pipeline, _, frames, errors = tracking
    graph.push(node, "mice")
    resident, intruder = node.mice
    resident.label, intruder.label = "Resident", "Intruder"
    node.image = make_image(1)
    wait_for(graph, lambda: len(frames) == 1)
    assert node.inputs["mice.0.track"].choices == ("Unbound", "#4", "#17")
    assert "detections" not in node.outputs
    np.testing.assert_array_equal(read_pixels(frames[0]["annotated"]), read_pixels(make_image(1)))

    resident.track, intruder.track = "#4", "#17"
    graph.flush()
    assert "#17" not in node.inputs["mice.0.track"].choices
    saved = graph.dump()
    assert saved["nodes"][0]["values"]["mice.0.label"] == "Resident"
    assert "mice.0.track" not in saved["nodes"][0]["values"]
    reopened = Graph().load(saved, [mouselite.MouseLite])[0]
    assert isinstance(reopened, mouselite.MouseLite)
    assert reopened.image is None
    assert reopened.mice[0].track == "Unbound"
    node.image = make_image(2)
    wait_for(graph, lambda: len(frames) == 2)
    named = frames[-1]
    assert named["mice.1.center"] == Point(20, 14)
    assert named["mice.0.center"] == Point(7, 14)
    assert named["mice.0.box"] == Box((Point(5, 10), Point(9, 18)))
    assert named["mice.0.score"] == pytest.approx(0.88)
    assert isinstance(named["mice.0.mask"], Shape)
    assert named["mice.0.keypoints_xy"].shape == (3, 2)
    assert named["mice.0.keypoints_visible"].tolist() == [True] * 3
    assert not np.array_equal(read_pixels(named["annotated"]), read_pixels(make_image(2)))
    np.testing.assert_array_equal(read_pixels(named["out"]), read_pixels(make_image(2)))
    node.image = make_image(3)
    wait_for(graph, lambda: len(frames) == 3)
    assert not frames[-1]["mice.1.present"]
    np.testing.assert_array_equal(read_pixels(frames[-1]["out"]), read_pixels(make_image(3)))
    assert not frames[-1]["mice.0.present"]
    assert all(
        frames[-1]["mice.0." + key] is None
        for key in ("center", "box", "score", "mask", "keypoints_xy", "keypoints_visible")
    )
    assert resident.track == "#4"
    node.image = make_image(4)
    wait_for(graph, lambda: len(frames) == 4)
    assert frames[-1]["mice.0.present"]
    assert not frames[-1]["mice.1.present"]
    resident.track = "Unbound"
    graph.flush()
    intruder.track = "#4"
    node.image = make_image(4)
    wait_for(graph, lambda: len(frames) == 5)
    assert frames[-1]["mice.1.center"] == Point(7, 14)
    assert not frames[-1]["mice.0.present"]
    assert len(pipeline.calls) == len(frames)
    assert not errors


def test_segmentation_worker_sends_only_the_shape_for_a_mask():
    mask = np.zeros((1, 1024, 1280), bool)
    mask[0, 10:20, 5:30] = True
    detections = Mock(xyxy=[[5, 10, 30, 20]], confidence=[0.9], tracker_id=[4], mask=mask, data={})
    (record,) = _worker.convert_detections(detections)
    assert isinstance(record["mask"], Shape)
    assert record["mask"].geometry.area == 250
    assert not any(isinstance(value, np.ndarray) for value in record.values())


@pytest.mark.usefixtures("app")
def test_segmentation_shape_matches_mask_pixels_in_graphics_nodes(tracking: tuple):
    graph, node, pipeline, _, frames, errors = tracking
    mask, overlay = graph.add(Mask), graph.add(Overlay)
    for target, port in ((mask, "shape"), (overlay, "shapes.0.shape")):
        graph.connect(node, "out", target, "value")
        graph.connect(node, "mice.0.mask", target, port)
    node.model = "Segmentation"
    expected = pipeline.mask
    expected[:] = False
    expected[:18, :12] = True
    expected[3:8, 2:5] = False
    expected[17, 12:28] = True
    expected[-1, -1] = True
    node.image = make_image(5)
    wait_for(graph, lambda: len(frames) == 1)
    node.mice[0].track = "#0"
    node.image = make_image(5)
    wait_for(graph, lambda: len(frames) == 2)
    assert mask.shape is overlay.shapes[0].shape is frames[-1]["mice.0.mask"]
    assert mask.shape.geometry.area == expected.sum()
    np.testing.assert_array_equal(read_pixels(mask.sent["out"])[..., 3] > 0, expected)
    assert not np.array_equal(read_pixels(overlay.sent["out"]), read_pixels(node.image))

    expected[:] = False
    node.image = make_image(5)
    wait_for(graph, lambda: len(frames) == 3)
    assert mask.shape == Shape(())
    assert not read_pixels(mask.sent["out"])[..., 3].any()
    node.image = make_image(3)
    wait_for(graph, lambda: len(frames) == 4)
    assert mask.shape is None
    assert overlay.shapes[0].shape is None
    assert not errors


@pytest.mark.usefixtures("app")
def test_video_wire_replays_the_current_frame_and_tracks_the_next(tracking: tuple):
    graph, node, pipeline, _, frames, errors = tracking
    video = graph.add(VideoNode)
    first = Video(None, make_image(1), 0)
    video.value = first
    graph.flush()
    graph.connect(video, "out", node, "image")
    wait_for(graph, lambda: len(frames) == 1)
    assert node.image is first.image
    second = Video(None, make_image(2), 0.1)
    video.value = second
    wait_for(graph, lambda: len(frames) == 2)
    assert node.image is second.image
    assert video.sent["out"] is second
    graph.pause()
    graph.play()
    graph.flush()
    assert node.worker is None
    video.value = Video(None, make_image(3), 0.2)
    wait_for(graph, lambda: len(frames) == 3)
    assert frames[-1]["frame_index"] == 0
    assert [red for _, red, _ in pipeline.calls] == [1, 2, 3]
    assert not errors


@pytest.mark.usefixtures("app")
def test_single_mouse_row_follows_replacement_id(tracking: tuple):
    graph, node, _, _, frames, errors = tracking
    overlay = graph.add(Overlay)
    graph.connect(node, "mice.0.box", overlay, "shapes.0.shape")
    row = node.mice[0]
    assert node.max_mice is None
    row.label = "Mouse 1"
    node.image = make_image(5)
    wait_for(graph, lambda: len(frames) == 1)
    assert row.track == "Unbound"
    assert not frames[-1]["mice.0.present"]
    row.track = "#0"
    for count, red in enumerate((3, 7), start=2):
        node.image = make_image(red)
        wait_for(graph, lambda count=count: len(frames) == count)
        assert row.track == "#0"
        assert not frames[-1]["mice.0.present"]
        assert overlay.shapes[0].shape is None

    node.image = make_image(6)
    wait_for(graph, lambda: len(frames) == 4)
    latest = frames[-1]
    assert row.track == "#2"
    assert latest["mice.0.present"]
    assert node.inputs["mice.0.track"].choices == ("Unbound", "#2")
    assert row.label == "Mouse 1"
    assert latest["mice.0.center"] == Point(5, 14)
    assert latest["mice.0.box"] == overlay.shapes[0].shape == Box((Point(3, 10), Point(7, 18)))
    assert latest["mice.0.score"] == pytest.approx(0.88)
    assert not errors


@pytest.mark.parametrize(("limit", "rows", "previous"), [(None, 1, 8), (None, 2, 5), (2, 1, 5)])
def test_multi_mouse_row_keeps_selected_id(tracking: tuple, limit: int | None, rows: int, previous: int):
    graph, node, _, _, frames, errors = tracking
    if rows == 2:
        graph.push(node, "mice")
    node.max_mice = limit
    node.image = make_image(5)
    wait_for(graph, lambda: len(frames) == 1)
    row = node.mice[0]
    row.track = "#0"
    node.image = make_image(previous)
    wait_for(graph, lambda: len(frames) == 2)
    node.image = make_image(6)
    wait_for(graph, lambda: len(frames) == 3)
    assert row.track == "#0"
    assert not frames[-1]["mice.0.present"]
    assert frames[-1]["mice.0.box"] is None
    assert not errors


def test_busy_worker_keeps_the_newest_image(tracking: tuple):
    graph, node, pipeline, _, frames, errors = tracking
    pipeline.release.clear()
    node.image = make_image(1)
    graph.flush()
    assert pipeline.entered.wait(2)
    for i in range(2, 7):
        node.image = make_image(i)
    graph.flush()
    pipeline.release.set()
    wait_for(graph, lambda: len(frames) == 2)
    assert pipeline.calls == [(0, 1, None), (5, 6, None)]
    first, latest = frames
    np.testing.assert_array_equal(read_pixels(first["out"]), read_pixels(make_image(1)))
    np.testing.assert_array_equal(read_pixels(latest["out"]), read_pixels(make_image(6)))
    assert first["skipped"] == 0
    assert latest["skipped"] == 4
    assert latest["frame_index"] == 5
    assert latest["time_s"] >= first["time_s"]
    assert not errors


@pytest.mark.parametrize("change", ["limit", "pause", "tracker", "remove"])
def test_session_change_discards_in_flight_frame(tracking: tuple, change: str):
    graph, node, pipeline, loads, frames, errors = tracking
    node.image = make_image(4)
    wait_for(graph, lambda: len(frames) == 1)
    pipeline.entered.clear()
    pipeline.release.clear()
    node.image = make_image(1)
    graph.flush()
    assert pipeline.entered.wait(2)
    if change == "limit":
        node.max_mice = 2
    elif change == "pause":
        graph.pause()
        graph.play()
    elif change == "tracker":
        node.tracker = "OC-SORT"
    else:
        worker = node.worker
        graph.remove(node)
        pipeline.release.set()
        assert worker.closed.wait(3)
        graph.flush()
        assert len(frames) == 1
        return
    node.image = make_image(2)
    graph.flush()
    pipeline.release.set()
    wait_for(graph, lambda: len(frames) == 2)
    assert frames[-1]["session"] == 2
    assert frames[-1]["frame_index"] == 0
    assert pipeline.calls == [(0, 4, None), (1, 1, None), (0, 2, node.max_mice)]
    if change == "tracker":
        assert loads[-1] == (("Detection", "Nano", ""), "ocsort", pipeline.model)
    elif change == "limit":
        assert len(loads) == 1
        assert pipeline.resets == 1
    else:
        assert len(loads) == 2
        assert loads[-1][-1] is None
    assert not errors


@pytest.mark.usefixtures("_local_worker")
def test_optional_dependency_failure_retries_on_play(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    monkeypatch.setitem(sys.modules, "mouselite", None)
    failures = []
    graph = Graph(failed=failures.append)
    node = graph.add(mouselite.MouseLite)
    graph.play()
    graph.flush()
    assert not failures
    path = tmp_path / "mouse.png"
    assert make_image(1).save(str(path))
    graph.set_file(node, "image", str(path))
    wait_for(graph, lambda: bool(failures))
    assert "uv sync --extra mouselite" in failures[0]
    assert "annotated" not in node.sent
    monkeypatch.setattr(_worker, "load_pipeline", lambda _frame, _model, _report_status: Pipeline())
    graph.pause()
    graph.play()
    wait_for(graph, lambda: "annotated" in node.sent)
    assert node.sent["session"] == 2
    assert node.sent["frame_index"] == 0
    out = node.sent["out"]
    assert isinstance(out, Image)
    np.testing.assert_array_equal(read_pixels(out), read_pixels(make_image(1)))
    graph.pause()


def test_play_retries_stalled_startup_and_worker_exit_leaves_graph_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    monkeypatch.chdir(Path(mouselite.__file__).resolve().parents[1])
    module = tmp_path / "mouselite.py"
    module.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "here = Path(__file__).parent\n"
        "(here / 'started').write_text(str(os.getpid()))\n"
        "if (here / 'exit').exists():\n"
        "    os._exit(17)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(mouselite.MouseLite)
    graph.play()
    try:
        node.image = make_image(1)
        wait_for(graph, (tmp_path / "started").exists, seconds=20)
        worker = node.worker
        assert worker is not None
        first = worker.process
        assert first.poll() is None
        assert node.sent["status"] == "Starting tracker"
        node.image = make_image(2)
        graph.flush()
        assert node.pending is not None
        assert not errors
        (tmp_path / "exit").touch()
        graph.pause()
        graph.play()
        node.image = make_image(3)
        wait_for(graph, lambda: bool(errors), seconds=20)
        assert first.poll() is not None
        assert node.worker is None
        status = node.sent["status"]
        assert isinstance(status, str)
        assert "worker disconnected" in status
        assert graph.is_playing
        assert "annotated" not in node.sent
    finally:
        graph.pause()


def test_model_download_shows_as_the_status(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    package = tmp_path / "mouselite"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "pipeline.py").write_text("Pipeline = None\n", encoding="utf-8")
    (package / "tracker.py").write_text("get_tracker = None\n", encoding="utf-8")
    (package / "models.py").write_text(
        "import time\n"
        "HF_REPO_ID, MOUSELITE = 'repo', 'mouselite'\n"
        "WEIGHTS = {'detection': 'det-{size}.pth'}\n"
        "def build_model(kind, size, weights):\n"
        "    if size == 'small':\n"
        "        raise RuntimeError('No model')\n"
        "    time.sleep(60)\n",
        encoding="utf-8",
    )
    (tmp_path / "huggingface_hub.py").write_text(
        "from types import SimpleNamespace\n"
        "def hf_hub_download(repo, file, dry_run):\n"
        "    return SimpleNamespace(will_download=(repo, file) == ('repo', 'det-nano.pth'))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    statuses, errors = [], []
    graph = Graph(failed=errors.append)
    node = graph.add(mouselite.MouseLite)
    graph.changed = lambda _owner, port: port == "status" and statuses.append(node.sent[port])
    graph.play()
    try:
        node.image = make_image(1)
        wait_for(graph, lambda: statuses[-1:] == ["Downloading model"], seconds=20)
        worker = node.worker
        assert worker is not None
        download = worker.process
        node.size = "Small"
        node.image = make_image(2)
        wait_for(graph, lambda: bool(errors), seconds=20)
        assert download.poll() is not None
        assert statuses == [
            "Waiting for image",
            "Starting tracker",
            "Downloading model",
            "Waiting for image",
            "Starting tracker",
            "Error: No model",
        ]
    finally:
        graph.pause()


@pytest.mark.usefixtures("app")
@pytest.mark.usefixtures("_local_worker")
def test_editor_binds_a_visible_track_and_switches_model_ports(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_worker, "load_pipeline", lambda _frame, _model, _report_status: Pipeline())
    scene = Scene({"mouselite": [mouselite.MouseLite]})
    scene.add(mouselite.MouseLite, QPointF())
    graph = scene.graph
    (node,) = graph.nodes
    assert isinstance(node, mouselite.MouseLite)
    graph.play()
    try:
        node.image = make_image(1)
        wait_for(graph, lambda: "annotated" in node.sent)
        scene.refresh()
        item = scene.node_items[node]
        row = item.column.itemAt(1)
        assert row is not None
        assert row.widget() is item.anchors[node, "status"]
        assert item.anchors[node, "out"] is item.anchors[node, "image"]
        status = item.fields[node, "status"][0]
        assert isinstance(status, QLineEdit)
        assert status.text() == "Tracking"
        picker = item.fields[node, "mice.0.track"][0]
        assert isinstance(picker, QComboBox)
        assert [picker.itemText(i) for i in range(picker.count())] == ["Unbound", "#4", "#17"]
        picker.textActivated.emit("#17")
        graph.flush()
        assert node.mice[0].track == "#17"
        view = item.figure
        assert isinstance(view, ImageView)
        assert view.image is node.sent["annotated"]
        limit = item.fields[node, "max_mice"][0]
        assert isinstance(limit, QLineEdit)
        assert limit.text() == ""
        node.image = make_image(2)
        wait_for(graph, lambda: node.sent["frame_index"] == 1)
        assert node.max_mice is None
        assert node.mice[0].track == "#17"
        assert node.sent["mice.0.present"]
        assert node.sent["mice.0.center"] == Point(20, 14)
        limit.setText("2")
        limit.returnPressed.emit()
        graph.flush()
        scene.refresh()
        assert node.max_mice == 2
        limit.setText("All")
        limit.returnPressed.emit()
        assert float(limit.text()) == 2
        limit.clear()
        limit.returnPressed.emit()
        graph.flush()
        assert node.max_mice is None
        assert (node, "mice.0.mask") not in item.anchors
        for kind, field in (("Segmentation", "mask"), ("Keypoints", "keypoints_xy")):
            node.model = kind
            graph.flush()
            scene.refresh()
            item = scene.node_items[node]
            assert (node, "mice.0." + field) in item.anchors
            assert node.mice[0].track == "Unbound"
            view = item.figure
            assert isinstance(view, ImageView)
            assert view.image is None
        assert (node, "size") not in item.anchors
    finally:
        graph.pause()


def test_detection_controls_reach_the_worker(tracking: tuple):
    graph, node, pipeline, loads, frames, errors = tracking
    node.max_mice, node.threshold, node.nms_threshold = 1, 0.25, 0.75
    node.model, node.size, node.custom_weights = "Segmentation", "Small", "local.pth"
    node.image = make_image(1)
    wait_for(graph, lambda: bool(frames))
    assert loads == [(("Segmentation", "Small", "local.pth"), "bytetrack", None)]
    assert (pipeline.top_k, pipeline.threshold, pipeline.nms_threshold) == (1, 0.25, 0.75)
    node.max_mice = 1.5
    node.image = make_image(2)
    graph.flush()
    assert errors
    assert "positive whole number" in errors[-1]
    node.max_mice = None
    node.image = make_image(2)
    wait_for(graph, lambda: len(frames) == 2)
    assert pipeline.top_k is None
    assert len(loads) == 1
