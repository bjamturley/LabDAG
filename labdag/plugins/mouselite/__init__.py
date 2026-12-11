"""Live multi-mouse tracking with the optional MouseLite models."""

from __future__ import annotations

import pickle
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from numbers import Real
from typing import IO, TYPE_CHECKING, NoReturn, cast

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter

import labdag as ld
from labdag.geometry import BoxType, PointType, ShapeType
from labdag.media.images import Image, ImagePreview, ImageType, ImageView, draw_label, ensure_drawing_application

if TYPE_CHECKING:
    from labdag.plugins.mouselite._worker import TrackRecord

MENU = "MouseLite"
UNBOUND = "Unbound"
# The statuses of a session that sent no frame yet.
STARTING = ("Starting tracker", "Downloading model")


@dataclass(frozen=True)
class Frame:
    image: Image
    index: int
    time_s: float
    skipped: int
    session: int
    model: tuple[str, str, str | None]
    tracker: str
    threshold: float
    nms: float
    limit: int | None


class InferenceWorker:
    def __init__(self):
        self.process = subprocess.Popen(
            # The plugins directory can be the working directory and contains a mouselite package.
            [sys.executable, "-P", "-m", "labdag.plugins.mouselite._worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None if sys.stderr is not None else subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        # Popen opens a pipe for each stream that takes PIPE.
        self.frames = cast("IO[bytes]", self.process.stdin)
        self.replies = cast("IO[bytes]", self.process.stdout)

    def track(self, frame: Frame, report_status: Callable[[str], None]) -> tuple[Image, list[TrackRecord]]:
        try:
            pickle.dump(frame, self.frames, protocol=pickle.HIGHEST_PROTOCOL)
            self.frames.flush()
            while isinstance(reply := pickle.load(self.replies), str):  # noqa: S301 - The private worker process writes this pipe.
                report_status(reply)
        except (OSError, EOFError) as error:
            code = self.process.poll()
            detail = f" (exit code {code})" if code is not None else ""
            raise RuntimeError(f"MouseLite worker disconnected{detail}. Pause and play the graph to retry.") from error
        if isinstance(reply, RuntimeError):
            raise reply
        return reply

    def stop(self):
        self.process.kill()

    def close(self):
        self.process.wait()
        self.frames.close()
        self.replies.close()


class MouseLite(ImagePreview, ld.Node[ImageView]):
    """Tracks mice across live images. Choose a model and one tracker per camera.

    Leave max_mice blank to track every mouse. A limit of 1 assigns ID 0 to the
    highest-scoring detection. Bind each Mouse row to a confirmed ID. With a blank limit, a single
    bound row follows a new confirmed ID until a frame contains more than one detection.
    Detection score measures the detector's confidence. Crossings can cause identity swaps.
    In Segmentation mode, each mouse's mask output supplies its shape in frame pixels.

    Each new image starts tracking. While the worker is busy, it keeps the newest waiting
    image. For each processed frame, out sends the original image and annotated shows
    the tracks. A saved canvas keeps the wire or file path that supplies images, and live
    frames stay in the current run. Install with 'uv sync --extra mouselite'.
    """

    KIND = "labdag.mouselite.tracker"
    TITLE = "MouseLite"
    image = ld.In(ImageType, should_persist=False)
    out = ld.Out(ImageType, like="image")
    model = ld.In(ld.Text, "Detection", choices=("Detection", "Segmentation", "Keypoints"), is_required=True)
    size = ld.In(ld.Text, "Nano", choices=("Nano", "Small", "Medium", "Large"), is_required=True)
    tracker = ld.In(
        ld.Text,
        "ByteTrack",
        choices=("ByteTrack", "SORT", "OC-SORT", "BoT-SORT", "C-BIoU", "McByte"),
        is_required=True,
    )
    custom_weights = ld.FileInput()
    max_mice = ld.In(ld.Number, None)
    threshold = ld.In(ld.Number, 0.5, is_required=True, low=0, high=1, has_slider=True)
    nms_threshold = ld.In(ld.Number, 0.5, is_required=True, low=0, high=1, has_slider=True)
    status = ld.Out(ld.Text, place="top")
    mice = ld.Stack(
        label=ld.In(ld.Text),
        track=ld.In(
            ld.Text,
            UNBOUND,
            choices=(UNBOUND,),
            beside="label",
            should_persist=False,
            should_sort_choices=False,
        ),
        present=ld.Out(ld.Bool),
        center=ld.Out(PointType),
        box=ld.Out(BoxType),
        score=ld.Out(ld.Number),
        mask=ld.Out(ShapeType),
        keypoints_xy=ld.Out(ld.Array),
        keypoints_visible=ld.Out(ld.Array),
    )
    annotated = ld.Out(ImageType)
    session = ld.Out(ld.Number)
    frame_index = ld.Out(ld.Number)
    time_s = ld.Out(ld.Number)
    skipped = ld.Out(ld.Number)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.skip_count = 0
        # Runs the reads of the current worker.
        self.executor: ThreadPoolExecutor | None = None
        self.next_index = 0
        self.has_seen_multiple_mice = False
        self.settings = None
        # The monotonic time of the latest start, in seconds.
        self.start_time = 0.0
        self.worker: InferenceWorker | None = None
        self.pending: Frame | None = None
        self.is_busy = False
        # The number of the current tracking session. New settings start a new session.
        self.current_session = 0
        self.visible_ids: tuple[str, ...] = ()
        self.is_session_failed = False

    def draw(self, figure: ImageView, /):
        figure.set_image(self.annotated if self.session == self.current_session else None)

    def find_hidden_ports(self) -> set[str]:
        hidden = {"size"} if self.model == "Keypoints" else set()
        for entry in self.mice:
            if self.model != "Segmentation":
                hidden.add(entry.format_port("mask"))
            if self.model != "Keypoints":
                hidden.update((entry.format_port("keypoints_xy"), entry.format_port("keypoints_visible")))
        return hidden

    def start(self):
        self.start_time = time.monotonic()
        self.settings = None
        self.touch()
        if self.image is not None and (self.is_session_failed or self.status in STARTING or not self.is_wired("image")):
            # A new frame queued before the first flush takes precedence over the retained image.
            self.graph.queue(
                partial(self.touch, "image"),
                self,
                is_active=lambda: self.graph.is_playing and self.settings is not None and self.next_index == 0,
                should_defer=True,
            )

    def stop(self):
        self.stop_worker()
        self.clear_bindings()

    def stop_worker(self):
        self.pending = None
        self.is_busy = False
        worker, executor = self.worker, self.executor
        if worker is not None and executor is not None:
            self.worker = self.executor = None
            worker.stop()
            # Reap the child and close its pipes after the in-flight read exits.
            executor.submit(worker.close)
            executor.shutdown(wait=False)

    def clear_bindings(self):
        self.visible_ids = ()
        for entry in self.mice:
            self.set_choices(entry.format_port("track"), (UNBOUND,), UNBOUND)

    def set_track_choices(self):
        selected = {entry.track for entry in self.mice}
        for entry in self.mice:
            track = entry.track
            choices = [key for key in self.visible_ids if key == track or key not in selected]
            if isinstance(track, str) and track != UNBOUND and track not in choices:
                choices.append(track)
            self.set_choices(entry.format_port("track"), (UNBOUND, *choices))

    def update(self, ports: set[str]):
        size = "Nano" if self.model == "Keypoints" else self.size
        model = self.model, size, self.custom_weights
        tracker = self.tracker.lower().replace("-", "")
        limit = self.max_mice
        settings = model, tracker, limit, self.graph.find_sources(self, "image")
        if self.settings != settings:
            if self.is_busy and self.status in STARTING:
                self.stop_worker()
            self.current_session += 1
            self.pending = None
            self.settings = settings
            self.clear_bindings()
            self.next_index = self.skip_count = 0
            self.is_session_failed = False
            self.has_seen_multiple_mice = False
            self.status = "Waiting for image"
            for entry in self.mice:
                self.send_mouse(entry, None)
        if "mice" in ports or any(entry.has_changed(ports, "track") for entry in self.mice):
            self.set_track_choices()

        if "image" not in ports or self.is_session_failed or self.image is None or self.image.isNull():
            return
        if limit is not None:
            if not isinstance(limit, Real) or not (float(limit).is_integer() and limit >= 1):
                raise ValueError("Max mice must be blank or a positive whole number.")
            limit = int(limit)
        if self.pending is not None:
            self.skip_count += 1
        frame = Frame(
            image=Image(self.image),
            index=self.next_index,
            time_s=time.monotonic() - self.start_time,
            skipped=self.skip_count,
            session=self.current_session,
            model=model,
            tracker=tracker,
            threshold=self.threshold,
            nms=self.nms_threshold,
            limit=limit,
        )
        self.next_index += 1
        if self.status == "Waiting for image":
            self.status = "Starting tracker"
        if self.is_busy:
            self.pending = frame
        else:
            self.submit(frame)

    def submit(self, frame: Frame):
        worker, executor = self.worker, self.executor
        if worker is None or executor is None:
            try:
                worker = self.worker = InferenceWorker()
            except OSError as error:
                self.fail(error)
            executor = self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="MouseLite")
        self.is_busy = True
        report_status = partial(self.post_status, worker)
        future = executor.submit(worker.track, frame, report_status)
        future.add_done_callback(partial(self.post_completion, worker, frame))

    def post_status(self, worker: InferenceWorker, status: str):
        self.post(setattr, self, "status", status, is_active=lambda: self.worker is worker)

    def post_completion(self, worker: InferenceWorker, frame: Frame, future: Future[tuple[Image, list[TrackRecord]]]):
        self.post(self.receive, frame, future, is_active=lambda: self.worker is worker)

    def receive(self, frame: Frame, future: Future[tuple[Image, list[TrackRecord]]]):
        self.is_busy = False
        pending, self.pending = self.pending, None
        try:
            annotated, records = future.result()
        except Exception as error:  # noqa: BLE001 - Report backend failures to the graph thread.
            self.stop_worker()
            if frame.session == self.current_session:
                self.fail(error)
        else:
            if frame.session == self.current_session:
                self.publish(frame, annotated, records)
        if pending is not None:
            self.submit(pending)

    def fail(self, error: Exception) -> NoReturn:
        self.is_session_failed = True
        self.status = f"Error: {error}"
        self.clear_bindings()
        for entry in self.mice:
            self.send_mouse(entry, None)
        raise error

    @staticmethod
    def send_mouse(entry: ld.Entry, record: TrackRecord | None):
        """Sends the outputs of a tracked mouse, or clears them for None."""
        entry.present = record is not None
        for key in ("center", "box", "score", "mask", "keypoints_xy", "keypoints_visible"):
            setattr(entry, key, record.get(key) if record is not None else None)

    def publish(self, frame: Frame, annotated: Image, records: list[TrackRecord]):
        # The tracker gives an unconfirmed detection a negative ID.
        confirmed = {
            f"#{record['track_id']}": record
            for record in sorted(records, key=lambda record: record["track_id"])
            if record["track_id"] >= 0
        }
        self.visible_ids = tuple(confirmed)
        self.set_track_choices()
        self.has_seen_multiple_mice |= len(records) > 1
        entries = self.mice
        if frame.limit is None and len(entries) == 1 and not self.has_seen_multiple_mice and confirmed:
            (track,) = confirmed
            (entry,) = entries
            if entry.track not in (UNBOUND, track):
                entry.track = track
        matches = []
        for entry in entries:
            track = entry.track
            matches.append((entry, confirmed.get(track) if isinstance(track, str) else None))
        labels = []
        for entry, record in matches:
            label = entry.label
            if record is not None and isinstance(label, str) and label:
                labels.append((label, record["box"].bounds))
        if labels:
            ensure_drawing_application()
            with QPainter(annotated) as painter:
                for label, box in labels:
                    draw_label(painter, annotated, box.left(), box.bottom(), label, Qt.GlobalColor.white)
        for entry, record in matches:
            self.send_mouse(entry, record)
        self.session = frame.session
        self.frame_index, self.time_s, self.skipped = frame.index, frame.time_s, frame.skipped
        self.out = frame.image
        self.annotated = annotated
        if self.status != "Tracking":
            self.status = "Tracking"
