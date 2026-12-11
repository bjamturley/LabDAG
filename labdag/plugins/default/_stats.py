"""Shared inputs and outputs for statistical nodes."""

from __future__ import annotations

from math import isfinite, isnan
from typing import Protocol

import numpy as np

import labdag as ld


def numbers(value: object) -> np.ndarray:
    data = np.asarray(value)
    if data.dtype.kind not in "biuf" or not np.isfinite(data).all():
        raise ValueError("Use finite, real numbers for every observation.")
    return data


def sample(value: object, minimum: int = 1, *, flatten: bool = False) -> np.ndarray:
    data = numbers(value)
    if flatten:
        data = data.ravel()
    if data.ndim != 1:
        raise ValueError("Use a one-dimensional sample.")
    if data.size < minimum:
        unit = "observation" if minimum == 1 else "observations"
        raise ValueError(f"Each sample needs at least {minimum} {unit}.")
    return data


def matched(*samples: np.ndarray) -> tuple[np.ndarray, ...]:
    if len({len(data) for data in samples}) != 1:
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

    def calculate(self, data: np.ndarray) -> float:
        """Reduces the sample to the statistic. update() calls it while every input holds a value."""
        raise NotImplementedError

    def update(self, _ports: set[str]) -> None:
        result = None
        try:
            if all(value is not None for value in self.values.values()):
                result = float(self.calculate(sample(self.array, flatten=True)))
        finally:
            self.out = result


class HypothesisTest(ld.Node):
    """Send both results together and clear them when a test lacks a valid result."""

    statistic = ld.Out(ld.Number)
    p_value = ld.Out(ld.Number)
    # The inputs that can lack a value when the test runs.
    optional_inputs: tuple[str, ...] = ()

    def calculate(self) -> Outcome:
        """Runs the test. update() calls it while every input outside optional_inputs holds a value."""
        raise NotImplementedError

    def update(self, _ports: set[str]) -> None:
        statistic = p_value = None
        try:
            if all(value is not None or name in self.optional_inputs for name, value in self.values.items()):
                result = self.calculate()
                if isnan(result.statistic) or not isfinite(result.pvalue):
                    raise ValueError("These observations give an undefined test result.")
                statistic, p_value = float(result.statistic), float(result.pvalue)
        finally:
            self.statistic, self.p_value = statistic, p_value
