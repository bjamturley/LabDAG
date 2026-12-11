"""The base of the nodes that act on a schedule."""

from __future__ import annotations

import threading
import time

import labdag as ld

# Seconds in one of each time unit that a node offers.
SECONDS = {"milliseconds": 0.001, "seconds": 1, "minutes": 60}
# The shortest interval between the fires of a schedule, in seconds.
SHORTEST_INTERVAL = SECONDS["milliseconds"]
# The longest stretch of missed fires that a schedule makes up, in seconds.
CATCH_UP = 1


class Ticker(ld.Node):
    """Calls `on_tick` once every `every` units of time while `enabled`.

    A subclass declares the every, unit, and enabled inputs.
    """

    every: ld.In[float | None]
    unit: ld.In[str]
    enabled: ld.In[bool | None]

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.changed = threading.Event()
        self.stopped = threading.Event()
        # The values of the inputs when the schedule last started.
        self.paced: dict[str, object] = {}
        # The thread that fires during a run.
        self.thread: threading.Thread | None = None

    def start(self):
        self.paced = dict(self.values)
        self.changed.clear()
        self.stopped.clear()
        self.thread = threading.Thread(target=self.tick, daemon=True)
        self.thread.start()

    def update(self, ports: set[str]):
        if any(self.inputs[name].type == ld.Trigger or self.values[name] != self.paced[name] for name in ports):
            self.paced = dict(self.values)
            self.changed.set()

    def on_tick(self):
        """Acts once on the schedule, on the thread of the graph."""
        raise NotImplementedError

    def tick(self):
        """Fires on schedule until stopped. A trigger or a changed input restarts the schedule.

        Fires at most once per SHORTEST_INTERVAL and catches up on at most CATCH_UP seconds of
        missed fires. Waits for a change while every is empty.
        """
        due = time.monotonic()
        paced = self.paced
        while not self.stopped.is_set():
            every = self.every
            if every is None:
                wait = None
            else:
                step = max(every * SECONDS[self.unit], SHORTEST_INTERVAL)
                due = max(due + step, time.monotonic() - CATCH_UP)
                wait = due - time.monotonic()
            if self.changed.wait(wait):
                self.changed.clear()
                paced = self.paced
                due = time.monotonic()
            elif self.enabled:
                self.post(self.on_tick, active=lambda paced=paced: self.paced is paced)

    def stop(self):
        self.stopped.set()
        self.changed.set()
        if self.thread is not None:
            self.thread.join()
        self.paced = {}
