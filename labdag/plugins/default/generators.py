"""Sources of values: counts, waves, and chance."""

import random

import numpy as np

import labdag as ld
from labdag.audio import SAMPLE_RATE

from .events import SECONDS, Ticker

# Each shape gives the height of a wave from -1 to 1 at a count of cycles.
SHAPES = {
    "Sine": lambda cycles: np.sin(2 * np.pi * cycles),
    "Triangle": lambda cycles: 4 * np.abs((cycles - 0.25) % 1 - 0.5) - 1,
    "Square": lambda cycles: np.where(cycles % 1 < 0.5, 1.0, -1.0),
    "Sawtooth": lambda cycles: 2 * (cycles % 1) - 1,
}


class Timer(Ticker, ld.Node):
    """Counts up or down from `time` by `every`, once every `every` units of time while `enabled`.

    Sends the count at each step. A count down stops at zero.
    The `reset` trigger sends `time` and restarts the interval.
    """

    KIND = "labdag.timer"
    time = ld.In(ld.Number)
    count = ld.In(ld.Text, "count up", choices=("count up", "count down"))
    every = ld.In(ld.Number, 1.0)
    unit = ld.In(ld.Text, "seconds", choices=tuple(SECONDS))
    enabled = ld.In(ld.Bool, True)
    reset = ld.In(ld.Trigger)
    out = ld.Out(ld.Number)
    # The count, once the graph plays.
    current = None

    def start(self):
        if self.current is None:
            self.current = self.time
        super().start()

    def update(self, ports):
        if "time" in ports or "reset" in ports:
            self.current = self.time
        self.out = self.current
        super().update(ports)

    def fire(self):
        step = self.every if self.count == "count up" else -min(self.every, max(self.current, 0))
        if step:
            self.current += step
            self.out = self.current


class Waveform(ld.Node):
    """Sends a wave of `frequency` hertz that lasts `duration` seconds.

    `phase` shifts the wave by degrees. `resolution` counts the samples in a second.
    """

    KIND = "labdag.waveform"
    shape = ld.In(ld.Text, "Sine", choices=tuple(SHAPES))
    frequency = ld.In(ld.Number, 440.0)
    phase = ld.In(ld.Number)
    duration = ld.In(ld.Number, 1.0)
    resolution = ld.In(ld.Number, float(SAMPLE_RATE))
    out = ld.Out(ld.Array)

    def update(self, ports):
        seconds = np.arange(int(self.duration * self.resolution)) / self.resolution
        cycles = self.frequency * seconds + self.phase / 360
        self.out = SHAPES[self.shape](cycles).astype(np.float32)


class Random(ld.Node):
    """Sends a random number from `low` to `high` when triggered."""

    KIND = "labdag.random"
    low = ld.In(ld.Number)
    high = ld.In(ld.Number, 1.0)
    trigger = ld.In(ld.Trigger, place="header")
    out = ld.Out(ld.Number)

    def update(self, ports):
        if "trigger" in ports:
            self.out = random.uniform(self.low, self.high)
