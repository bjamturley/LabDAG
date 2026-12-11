"""Sources of values: counts, times, waves, and chance."""

import random
import time

import numpy as np

import labdag as ld
from labdag.signals import SAMPLE_RATE, Signal, SignalType

from ._tickers import SECONDS, Ticker

# The fraction of each square-wave cycle at the high level.
SQUARE_DUTY_CYCLE = 0.5
# The quarter-cycle shift that starts the triangle wave at zero and rising, in step with the sine wave.
TRIANGLE_PHASE = 0.25
# Degrees of phase in one wave cycle.
DEGREES_PER_CYCLE = 360

# Each shape gives the height of a wave from -1 to 1 at a count of cycles.
SHAPES = {
    "Sine": lambda cycles: np.sin(2 * np.pi * cycles),
    "Triangle": lambda cycles: 2 * np.abs(2 * ((cycles - TRIANGLE_PHASE) % 1) - 1) - 1,
    "Square": lambda cycles: np.where(cycles % 1 < SQUARE_DUTY_CYCLE, 1.0, -1.0),
    "Sawtooth": lambda cycles: 2 * (cycles % 1) - 1,
}


class Timer(Ticker):
    """Counts up or down from `time` by `every`, once every `every` units of time while `enabled`.

    Sends the count at each step. A count down stops at zero.
    The `reset` trigger sends `time` and restarts the interval.
    """

    KIND = "labdag.timer"
    time = ld.In(ld.Number)
    count = ld.In(ld.Text, "count up", choices=("count up", "count down"))
    every = ld.In(ld.Number, 1.0)
    unit = ld.In(ld.Text, "seconds", choices=tuple(SECONDS), is_required=True)
    enabled = ld.In(ld.Bool, default=True)
    reset = ld.In(ld.Trigger)
    out = ld.Out(ld.Number)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        # The count that the timer sends. Play sets it from time.
        self.current: float | None = None

    def start(self):
        if self.current is None:
            self.current = self.time
        super().start()

    def update(self, ports: set[str]):
        if "time" in ports or "reset" in ports:
            self.current = self.time
        self.out = self.current
        super().update(ports)

    def tick(self):
        # A Timer behind an unfinished upstream update runs a queued tick before the update
        # that restarts its schedule, so every can be empty here.
        if self.every is None or self.current is None:
            return
        step = self.every if self.count == "count up" else -min(self.every, max(self.current, 0))
        if step:
            self.current += step
            self.out = self.current


class Stopwatch(ld.Node):
    """Sends the time since play at each trigger, and the time since the trigger before it.

    The first trigger measures its interval from play. Reset starts both counts from zero.
    """

    KIND = "labdag.stopwatch"
    trigger = ld.In(ld.Trigger, place="header")
    reset = ld.In(ld.Trigger)
    unit = ld.In(ld.Text, "seconds", choices=tuple(SECONDS), is_required=True)
    elapsed = ld.Out(ld.Number)
    interval = ld.Out(ld.Number)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.began = 0.0
        self.lap = 0.0

    def start(self):
        self.began = self.lap = time.perf_counter()

    def update(self, ports: set[str]):
        # The performance counter resolves microseconds on every platform.
        now = time.perf_counter()
        if "reset" in ports:
            self.began = self.lap = now
        if "trigger" in ports:
            scale = SECONDS[self.unit]
            self.elapsed, self.interval = (now - self.began) / scale, (now - self.lap) / scale
            self.lap = now


class Waveform(ld.Node):
    """Sends a wave of `frequency` hertz that lasts `duration` seconds.

    `phase` shifts the wave by degrees. `sample_rate` counts the samples in a second.
    """

    KIND = "labdag.waveform"
    shape = ld.In(ld.Text, "Sine", choices=tuple(SHAPES), is_required=True)
    frequency = ld.In(ld.Number, 440.0, is_required=True)
    phase = ld.In(ld.Number, is_required=True)
    duration = ld.In(ld.Number, 1.0, is_required=True)
    sample_rate = ld.In(ld.Number, float(SAMPLE_RATE), is_required=True)
    out = ld.Out(SignalType)

    def update(self, _ports: set[str]):
        seconds = np.arange(int(self.duration * self.sample_rate)) / self.sample_rate
        cycles = self.frequency * seconds + self.phase / DEGREES_PER_CYCLE
        self.out = Signal(SHAPES[self.shape](cycles), self.sample_rate)


class Random(ld.Node):
    """Sends a random number from `low` to `high` on each trigger.

    Set `seed` to repeat a sequence. Clear it to start a fresh random sequence.
    """

    KIND = "labdag.random"
    low = ld.In(ld.Number, is_required=True)
    high = ld.In(ld.Number, 1.0, is_required=True)
    seed = ld.In(ld.Number, None)
    trigger = ld.In(ld.Trigger, place="header")
    out = ld.Out(ld.Number)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.rng = None

    def update(self, ports: set[str]):
        if self.rng is None or "seed" in ports:
            seed = self.seed
            self.rng = random.Random(seed.item() if isinstance(seed, np.generic) else seed)
        if "trigger" in ports:
            self.out = self.rng.uniform(self.low, self.high)
