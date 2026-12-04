"""MouseLite inference in a dedicated Python process."""

import logging
import os
import pickle
import sys

import numpy as np
import shapely

from labdag.geometry import Box, Point, Shape
from labdag.images import Image, pixels

MENU = "mouselite"


def load_pipeline(frame, model):
    try:
        from mouselite import models
    except ModuleNotFoundError as error:
        if error.name != "mouselite":
            raise
        raise RuntimeError("Install MouseLite with 'uv sync --extra mouselite'.") from error

    from mouselite.pipeline import Pipeline
    from mouselite.tracker import get_tracker

    if model is None:
        kind, size, custom_weights = frame.model
        weights = custom_weights or models.MOUSELITE
        model = models.build_model(kind.lower(), size.lower(), weights).inference(compile=False)
    return Pipeline(model, get_tracker(frame.tracker), every=1)


def track_records(detections):
    records = []
    for i, corners in enumerate(detections.xyxy):
        x1, y1, x2, y2 = map(float, corners)
        box = Box((Point(x1, y1), Point(x2, y2)))
        record = {
            "track_id": int(detections.tracker_id[i]),
            "score": float(detections.confidence[i]),
            "box": box,
            "center": box.center(),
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
        self.pipeline = self.model = self.tracker = self.session = None

    def track(self, frame):
        if self.pipeline is None or (frame.model, frame.tracker) != (self.model, self.tracker):
            model = self.pipeline.model if self.pipeline and self.model == frame.model else None
            self.pipeline = None
            self.pipeline = load_pipeline(frame, model)
            self.model, self.tracker = frame.model, frame.tracker
        elif self.session != frame.session:
            self.pipeline.reset()
        self.session = frame.session
        self.pipeline.threshold, self.pipeline.nms_threshold = frame.threshold, frame.nms
        self.pipeline.top_k = frame.limit
        bgr = pixels(frame.image, bgr=True)
        detections = self.pipeline.process_frame(bgr, frame.index)
        annotated = self.pipeline.annotate(bgr, detections)
        return Image.from_array(annotated, bgr=True), track_records(detections)


def main():
    # Reserve the result pipe for frames. Model libraries can write diagnostics to stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as results:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        tracker = Tracker()
        while True:
            try:
                frame = pickle.load(sys.stdin.buffer)
            except EOFError:
                return
            try:
                result = tracker.track(frame)
            except Exception as error:
                logging.exception("MouseLite inference failed")
                result = str(error) or type(error).__name__
            pickle.dump(result, results, protocol=pickle.HIGHEST_PROTOCOL)
            results.flush()


if __name__ == "__main__":
    main()
