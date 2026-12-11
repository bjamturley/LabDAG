"""Shared inputs and outputs for statistical nodes."""

from __future__ import annotations

from math import isfinite, isnan
from typing import Protocol

import numpy as np

import labdag as ld
from labdag.types import NUMERIC_DTYPE_KINDS


def to_numbers(value: object) -> np.ndarray:
    numbers = np.asarray(value)
    if numbers.dtype.kind not in NUMERIC_DTYPE_KINDS or not np.isfinite(numbers).all():
        raise ValueError("Use finite, real numbers for every observation.")
    return numbers


def to_sample(value: object, minimum: int = 1, *, should_flatten: bool = False) -> np.ndarray:
    observations = to_numbers(value)
    if should_flatten:
        observations = observations.ravel()
    if observations.ndim != 1:
        raise ValueError("Use a one-dimensional sample.")
    if observations.size < minimum:
        unit = "observation" if minimum == 1 else "observations"
        raise ValueError(f"Each sample needs at least {minimum} {unit}.")
    return observations


def pair_samples(*samples: np.ndarray) -> tuple[np.ndarray, ...]:
    """Returns the samples, or raises ValueError when their lengths differ."""
    if len({len(sample) for sample in samples}) != 1:
        raise ValueError("Paired samples must have the same length.")
    return samples


class Outcome(Protocol):
    """The statistic and p-value of a SciPy test."""

    @property
    def statistic(self) -> float: ...

    @property
    def pvalue(self) -> float: ...


class SampleStatistic(ld.Node):
    """Reduce all observations in a List or Array to one Number."""

    array = ld.In(ld.Array | ld.List)
    out = ld.Out(ld.Number)

    def calculate(self, observations: np.ndarray) -> float:
        """Reduces the sample to the statistic. update() calls it while every input holds a value."""
        raise NotImplementedError

    def update(self, _ports: set[str]):
        statistic = None
        try:
            if all(value is not None for value in self.values.values()):
                statistic = float(self.calculate(to_sample(self.array, should_flatten=True)))
        finally:
            self.out = statistic


class HypothesisTest(ld.Node):
    """Send both results together and clear them when a test lacks a valid result."""

    statistic = ld.Out(ld.Number)
    p_value = ld.Out(ld.Number)
    # The inputs that can lack a value when the test runs.
    optional_inputs: tuple[str, ...] = ()

    def calculate(self) -> Outcome:
        """Runs the test. update() calls it while every input outside optional_inputs holds a value."""
        raise NotImplementedError

    def update(self, _ports: set[str]):
        statistic = p_value = None
        try:
            if all(value is not None or name in self.optional_inputs for name, value in self.values.items()):
                outcome = self.calculate()
                if isnan(outcome.statistic) or not isfinite(outcome.pvalue):
                    raise ValueError("These observations give an undefined test result.")
                statistic, p_value = float(outcome.statistic), float(outcome.pvalue)
        finally:
            self.statistic, self.p_value = statistic, p_value
