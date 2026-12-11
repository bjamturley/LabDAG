"""The base of the nodes that do their work on a worker thread."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import labdag as ld


class Step(ld.Node):
    """Does its work on a worker thread, as the work takes long on a long recording."""

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        # The token of the newest call of `compute`.
        self.request: object | None = None

    def compute(self, work: Callable, *inputs: object, done: Callable | None = None):
        """Completes this update on the graph thread before downstream nodes run."""
        self.request = request = object()
        self.graph.wait_for_update(self, is_waiting=True)

        def receive(result: object) -> None:
            (done or self.send)(result)
            self.end_request()

        self.background(
            partial(work, *inputs),
            receive,
            should_keep_latest=True,
            active=lambda: self.request is request,
            on_error=self.fail_request,
        )

    def fail_request(self):
        try:
            self.send(None)
        finally:
            self.end_request()

    def end_request(self):
        """Releases downstream nodes and discards later results for this request."""
        self.request = None
        self.graph.wait_for_update(self, is_waiting=False)

    def stop(self):
        if self.request is not None:
            self.end_request()
            self.touch()

    def send(self, result: object):
        """Sends the result of the work on `out`."""
        self.emit("out", result)
