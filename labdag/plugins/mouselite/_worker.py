"""MouseLite inference in a dedicated Python process."""

from __future__ import annotations

import logging
import os
import pickle
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Required, TypedDict, cast

import numpy as np
import shapely

from labdag.geometry import Box, Point, Shape
from labdag.media.images import Image, read_pixels

if TYPE_CHECKING:
    from supervision import Detections

    from labdag.plugins.mouselite import Frame
    from mouselite.pipeline import MLModel, Pipeline


class TrackRecord(TypedDict, total=False):
    """The outputs of one tracked mouse in one frame, in frame pixels."""

    track_id: Required[int]
    score: Required[float]
    box: Required[Box]
    center: Required[Point | None]
    mask: Shape
    keypoints_xy: np.ndarray
    keypoints_visible: np.ndarray


def load_pipeline(frame: Frame, model: MLModel | None, report_status: Callable[[str], None]) -> Pipeline:
    try:
        from mouselite import models
    except ModuleNotFoundError as error:
        if error.name != "mouselite":
            raise
        raise RuntimeError("Install MouseLite with 'uv sync --extra mouselite'.") from error

    from huggingface_hub import hf_hub_download

    from mouselite.pipeline import Pipeline
    from mouselite.tracker import get_tracker

    if model is None:
        kind, size, custom_weights = frame.model
        kind, size = kind.lower(), size.lower()
        if not custom_weights:
            file = models.WEIGHTS[kind].format(size=size)
            if hf_hub_download(models.HF_REPO_ID, file, dry_run=True).will_download:
                report_status("Downloading model")
        weights = custom_weights or models.MOUSELITE
        model = models.build_model(kind, size, weights).inference(compile=False)
    return Pipeline(model, get_tracker(frame.tracker), every=1)


def convert_detections(detections: Detections) -> list[TrackRecord]:
    # The pipeline's tracker gives each detection an ID, and its model gives each a score.
    track_ids = cast("np.ndarray", detections.tracker_id)
    scores = cast("np.ndarray", detections.confidence)
    records = []
    for i, corners in enumerate(detections.xyxy):
        x1, y1, x2, y2 = map(float, corners)
        box = Box((Point(x1, y1), Point(x2, y2)))
        record: TrackRecord = {
            "track_id": int(track_ids[i]),
            "score": float(scores[i]),
            "box": box,
            "center": box.find_center(),
        }
        if detections.mask is not None:
            mask = detections.mask[i]
            # Each pair of transitions encloses a horizontal run of foreground pixels.
            rows, edges = np.diff(mask, axis=1, prepend=False, append=False).nonzero()
            y = rows[::2]
            runs = shapely.box(edges[::2], y, edges[1::2], y + 1)
            record["mask"] = Shape.from_area(shapely.union_all(runs).simplify(0))
        for key in ("keypoints_xy", "keypoints_visible"):
            if key in detections.data:
                record[key] = detections.data[key][i]
        records.append(record)
    return records


class Tracker:
    def __init__(self):
        self.pipeline: Pipeline | None = None
        self.model: tuple[str, str, str | None] | None = None
        self.tracker: str | None = None
        self.session: int | None = None

    def track(self, frame: Frame, report_status: Callable[[str], None]) -> tuple[Image, list[TrackRecord]]:
        if self.pipeline is None or (frame.model, frame.tracker) != (self.model, self.tracker):
            model = self.pipeline.model if self.pipeline and self.model == frame.model else None
            # Releases the old pipeline before the new one loads. A failed load leaves None, and
            # the next frame loads again.
            self.pipeline = None
            self.pipeline = load_pipeline(frame, model, report_status)
            self.model, self.tracker = frame.model, frame.tracker
        elif self.session != frame.session:
            self.pipeline.reset()
        self.session = frame.session
        self.pipeline.threshold, self.pipeline.nms_threshold = frame.threshold, frame.nms
        self.pipeline.top_k = frame.limit
        bgr = read_pixels(frame.image, is_bgr=True)
        detections = self.pipeline.process_frame(bgr, frame.index)
        annotated = self.pipeline.annotate(bgr, detections)
        return Image.from_array(annotated, is_bgr=True), convert_detections(detections)


def main():
    # Sends replies on a copy of stdout and points stdout at stderr, as model libraries can write
    # diagnostics to stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(message: object):
            pickle.dump(message, replies, protocol=pickle.HIGHEST_PROTOCOL)
            replies.flush()

        tracker = Tracker()
        while True:
            try:
                frame = pickle.load(sys.stdin.buffer)  # noqa: S301 - The parent process writes this pipe.
            except EOFError:
                return
            # The worker answers a frame with its statuses as text, then its annotated image and its
            # records, or its error.
            try:
                reply = tracker.track(frame, send)
            except Exception as error:
                logging.getLogger(__name__).exception("MouseLite inference failed")
                reply = RuntimeError(str(error) or type(error).__name__)
            send(reply)


if __name__ == "__main__":
    main()
