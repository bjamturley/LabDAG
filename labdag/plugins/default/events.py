"""Event sources and controls."""

from __future__ import annotations

import datetime as dt
import heapq
import math
import threading
import time
from datetime import UTC, datetime

import labdag as ld

from ._tickers import SECONDS, Ticker
from .system import DatetimeType

# The longest wait of a Scheduler between wall-clock checks, in seconds, so clock changes reach the schedule.
CLOCK_CHECK_SECONDS = 60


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
    duration = ld.In(ld.Number, 1.0, is_required=True)
    unit = ld.In(ld.Text, "seconds", choices=tuple(SECONDS), is_required=True)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.changed = threading.Condition()
        # A heap of the monotonic times of the pending fires.
        self.deadlines: list[float] = []
        self.is_stopped = False
        # The thread that fires during a run.
        self.thread: threading.Thread | None = None

    def start(self):
        self.deadlines = []
        self.is_stopped = False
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
        while True:
            with self.changed:
                if self.is_stopped:
                    return
                if not self.deadlines:
                    self.changed.wait()
                    continue
                remaining = self.deadlines[0] - time.monotonic()
                if remaining > 0:
                    self.changed.wait(min(remaining, threading.TIMEOUT_MAX))
                    continue
                heapq.heappop(self.deadlines)
            self.post(self.fire, "out")

    def stop(self):
        with self.changed:
            self.is_stopped = True
            self.changed.notify()
        if self.thread is not None:
            self.thread.join()


class Clock(Ticker):
    """Fires once every `every` units of time while `enabled`."""

    KIND = "labdag.clock"
    every = ld.In(ld.Number, 1.0)
    unit = ld.In(ld.Text, "seconds", choices=tuple(SECONDS), is_required=True)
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
        pending: list[tuple[float, ld.Entry, dt.datetime]] = []
        for entry in self.times:
            moment = entry.datetime
            if not isinstance(moment, dt.datetime):
                continue
            seconds = (moment - (local_now if moment.tzinfo is None else now)).total_seconds()
            # An armed row stays due until its signal gets a turn on the graph.
            if seconds < 0 and self.armed.get(entry.key) != moment:
                self.set_local(entry.port("datetime"), None)
            else:
                pending.append((seconds, entry, moment))
        pending.sort(key=lambda row: row[0])

        should_fire = bool(pending) and "due" in ports and pending[0][0] <= 0
        if should_fire:
            _, entry, moment = pending.pop(0)
            self.previous = moment
            self.set_local(entry.port("datetime"), None)
        self.armed = {entry.key: moment for _, entry, moment in pending}
        upcoming = pending[0][2] if pending else None
        scheduled = self.next
        if upcoming is not scheduled or should_fire or "next" not in self.sent:
            self.next = upcoming
        if should_fire:
            self.out = True

        if self.alarm is not None and upcoming == scheduled and "due" not in ports:
            return
        self.stop()
        if not pending:
            return

        def wake() -> None:
            self.post(self.touch, "due", active=lambda: self.alarm is alarm)

        self.alarm = alarm = threading.Timer(min(CLOCK_CHECK_SECONDS, max(0, pending[0][0])), wake)
        alarm.daemon = True
        alarm.start()

    def stop(self):
        if self.alarm is not None:
            self.alarm.cancel()
            self.alarm = None
