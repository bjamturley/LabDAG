"""Event sources and controls."""

from __future__ import annotations

import heapq
import math
import threading
import time
from datetime import UTC, datetime

import labdag as ld

from .system import DatetimeType

SECONDS = {"milliseconds": 0.001, "seconds": 1, "minutes": 60}


class Button(ld.Node):
    """Fires once per click or when its input turns true."""

    KIND = "labdag.button"
    value = ld.In(ld.Trigger)
    out = ld.Out(ld.Trigger, like="value")

    def update(self, ports: set[str]):
        if "value" in ports:
            self.out = True


class Listener(ld.Node):
    """Passes each input value through and fires a trigger when it arrives."""

    KIND = "labdag.listener"
    value = ld.In(ld.Any)
    out = ld.Out(ld.Any, like="value")
    trigger = ld.Out(ld.Trigger)

    def update(self, ports: set[str]):
        if "value" in ports:
            self.out = self.value
            self.trigger = True


class Delay(ld.Node):
    """Fires once per trigger after its duration elapses. Pausing cancels pending triggers."""

    KIND = "labdag.delay"
    trigger = ld.In(ld.Trigger, place="header")
    out = ld.Out(ld.Trigger, like="trigger")
    duration = ld.In(ld.Number, 1.0)
    unit = ld.In(ld.Text, "seconds", choices=tuple(SECONDS))

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.changed = threading.Condition()
        self.deadlines = []
        self.thread = None

    def start(self):
        self.deadlines = []
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def update(self, ports: set[str]):
        if "trigger" not in ports:
            return
        seconds = self.duration * SECONDS[self.unit]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Delay duration must be finite and nonnegative.")
        with self.changed:
            heapq.heappush(self.deadlines, time.monotonic() + seconds)
            self.changed.notify()

    def run(self):
        deadlines = self.deadlines
        while True:
            with self.changed:
                if self.deadlines is None:
                    return
                if not deadlines:
                    self.changed.wait()
                    continue
                remaining = deadlines[0] - time.monotonic()
                if remaining > 0:
                    self.changed.wait(min(remaining, threading.TIMEOUT_MAX))
                    continue
                heapq.heappop(deadlines)
            self.post(self.fire, "out")

    def stop(self):
        with self.changed:
            self.deadlines = None
            self.changed.notify()
        self.thread.join()


class Ticker:
    """Calls `on_tick` once every `every` units of time while `enabled`."""

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.changed = threading.Event()
        self.stopped = threading.Event()
        self.paced = None
        self.thread = None

    def start(self):
        # The values of the inputs when the schedule last started.
        self.paced = dict(self.values)
        self.changed.clear()
        self.stopped.clear()
        self.thread = threading.Thread(target=self.tick, daemon=True)
        self.thread.start()

    def update(self, ports: set[str]):
        if any(self.inputs[name].type == ld.Trigger or self.values[name] != self.paced[name] for name in ports):
            self.paced = dict(self.values)
            self.changed.set()

    def tick(self):
        """Fires on schedule until stopped. A trigger or a changed input restarts the schedule.

        Catches up on at most one second of missed fires.
        """
        due = time.monotonic()
        paced = self.paced
        while not self.stopped.is_set():
            step = max(self.every * SECONDS[self.unit], 0.001)
            due = max(due + step, time.monotonic() - 1)
            if self.changed.wait(due - time.monotonic()):
                self.changed.clear()
                paced = self.paced
                due = time.monotonic()
            elif self.enabled:
                self.post(self.on_tick, active=lambda paced=paced: self.paced is paced)

    def stop(self):
        self.stopped.set()
        self.changed.set()
        self.thread.join()
        self.paced = None


class Clock(Ticker, ld.Node):
    """Fires once every `every` units of time while `enabled`."""

    KIND = "labdag.clock"
    every = ld.In(ld.Number, 1.0)
    unit = ld.In(ld.Text, "seconds", choices=tuple(SECONDS))
    enabled = ld.In(ld.Bool, default=True)
    out = ld.Out(ld.Trigger)

    def on_tick(self):
        self.out = True


class Scheduler(ld.Node):
    """Fires once per Datetime in chronological order. Each signal empties its row.

    Next shows the earliest pending time. Previous shows the time of the last signal.
    Clear empties all rows and both outputs. Play skips times that passed during a pause.
    """

    KIND = "labdag.scheduler"
    times = ld.Stack(datetime=ld.In(DatetimeType, None))
    clear = ld.In(ld.Trigger)
    next = ld.Out(DatetimeType)
    previous = ld.Out(DatetimeType)
    out = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.alarm = None
        self.armed = {}

    def start(self):
        self.armed.clear()
        self.touch()

    def update(self, ports: set[str]):
        if "clear" in ports:
            self.stop()
            self.armed.clear()
            for entry in self.times:
                if entry.datetime is not None:
                    self.set_local(entry.port("datetime"), None)
            self.next = self.previous = None
            return

        now = datetime.now(UTC)
        local_now = now.astimezone().replace(tzinfo=None)
        pending = []
        for entry in self.times:
            moment = entry.datetime
            if moment is None:
                continue
            seconds = (moment - (local_now if moment.tzinfo is None else now)).total_seconds()
            # An armed row stays due until its signal gets a turn on the graph.
            if seconds < 0 and self.armed.get(entry.key) != moment:
                self.set_local(entry.port("datetime"), None)
            else:
                pending.append((seconds, entry))
        pending.sort(key=lambda item: item[0])

        fired = bool(pending) and "due" in ports and pending[0][0] <= 0
        if fired:
            _, entry = pending.pop(0)
            self.previous = entry.datetime
            self.set_local(entry.port("datetime"), None)
        self.armed = {entry.key: entry.datetime for _, entry in pending}
        upcoming = pending[0][1].datetime if pending else None
        scheduled = self.next
        if upcoming is not scheduled or fired or "next" not in self.sent:
            self.next = upcoming
        if fired:
            self.out = True

        if self.alarm is not None and upcoming == scheduled and "due" not in ports:
            return
        self.stop()
        if not pending:
            return

        def wake() -> None:
            self.post(self.touch, "due", active=lambda: self.alarm is alarm)

        # Recheck the wall clock during long waits so clock changes reach the schedule.
        self.alarm = alarm = threading.Timer(min(60, max(0, pending[0][0])), wake)
        alarm.daemon = True
        alarm.start()

    def stop(self):
        if self.alarm is not None:
            self.alarm.cancel()
            self.alarm = None
