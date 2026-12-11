"""Signals: samples of one or more channels at a rate in hertz."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

import labdag as ld
from labdag.types import MATRIX_DIMENSIONS

# The default sample rate in hertz. 48 kHz is the standard rate of professional audio and video.
SAMPLE_RATE = 48000
# A mono signal holds a 1-D array of samples, and a multichannel signal a frames-by-channels matrix.
MONO_DIMENSIONS = 1


def check_sample_rate(value: float) -> None:
    """Raises ValueError for a sample rate that is not positive and finite."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Sample rate must be positive and finite.")


@dataclass(eq=False)
class Signal:
    """Mono samples or a frames-by-channels array at a rate in hertz.

    `channels` names each channel in order. A signal without names leaves it empty.
    """

    wire_type: ClassVar[ld.DataType[Signal]]
    samples: np.ndarray
    sample_rate: float
    channels: tuple[str, ...] = ()

    def __post_init__(self):
        samples = np.asarray(self.samples)
        if (
            samples.ndim not in (MONO_DIMENSIONS, MATRIX_DIMENSIONS)
            or samples.dtype.kind not in "fiu"
            or samples.shape[1:] == (0,)
        ):
            raise ValueError("A signal requires real samples in a mono or frames-by-channels array.")
        self.samples = np.asarray(samples, dtype=np.float32)
        check_sample_rate(self.sample_rate)
        self.channels = tuple(self.channels)
        if self.channels and len(self.channels) != self.width:
            raise ValueError(f"{len(self.channels)} names label {self.width} channels.")

    @property
    def width(self) -> int:
        """The number of channels."""
        return 1 if self.samples.ndim == MONO_DIMENSIONS else self.samples.shape[1]

    def __str__(self) -> str:
        names = f" ({', '.join(self.channels)})" if self.channels else ""
        unit = "channel" if self.width == 1 else "channels"
        return f"{len(self.samples)} frames, {self.width} {unit}{names}, {self.sample_rate:g} Hz"

    @classmethod
    def wrap(cls, value: Signal | np.ndarray, sample_rate: float = SAMPLE_RATE) -> Signal:
        """Returns a signal as it is, or gives a rate to the samples of a plain array."""
        return value if isinstance(value, Signal) else cls(value, sample_rate)

    @classmethod
    def read(cls, path: str) -> Signal:
        import soundfile as sf

        samples, sample_rate = sf.read(path, dtype="float32")
        return cls(samples, sample_rate)


SignalType = Signal.wire_type = ld.register_type(
    ld.DataType(
        "Signal",
        color="#44a88d",
        takes=(ld.Array,),
        load_file=Signal.read,
        file_filter="Audio files (*.wav *.flac *.ogg *.aif *.aiff *.mp3 *.au *.caf);;All files (*)",
    )
)
# An Array input on a Signal wire receives the samples.
ld.register_cast(SignalType, ld.Array, lambda signal: signal.samples)
