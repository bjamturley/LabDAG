"""Signals: samples of one or more channels at a rate in hertz."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

import labdag as ld

SAMPLE_RATE = 48000


def rate(value: object):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    return value


@dataclass(eq=False)
class Signal:
    """Mono samples or a frames-by-channels array at a rate in hertz.

    `channels` names each channel in order. A signal without names leaves it empty.
    """

    wire_type: ClassVar[ld.DataType[Signal]]
    samples: np.ndarray
    sample_rate: float
    channels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        data = np.asarray(self.samples)
        if data.ndim not in (1, 2) or data.dtype.kind not in "fiu" or data.shape[1:] == (0,):
            raise ValueError("A signal requires real samples in a mono or frames-by-channels array.")
        self.samples = np.asarray(data, dtype=np.float32)
        self.sample_rate = rate(self.sample_rate)
        self.channels = tuple(self.channels)
        if self.channels and len(self.channels) != self.width:
            raise ValueError(f"{len(self.channels)} names label {self.width} channels.")

    @property
    def width(self) -> int:
        """The number of channels."""
        return 1 if self.samples.ndim == 1 else self.samples.shape[1]

    def __str__(self) -> str:
        names = f" ({', '.join(self.channels)})" if self.channels else ""
        unit = "channel" if self.width == 1 else "channels"
        return f"{len(self.samples)} frames, {self.width} {unit}{names}, {self.sample_rate:g} Hz"

    @classmethod
    def of(cls, value: Signal | np.ndarray, sample_rate: float = SAMPLE_RATE) -> Signal:
        """Returns a signal as it is, or gives a rate to the samples of a plain array."""
        return value if isinstance(value, Signal) else cls(value, sample_rate)

    @classmethod
    def read(cls, path: str) -> Signal:
        import soundfile as sf  # noqa: PLC0415 - Load the native audio library on first use.

        data, sample_rate = sf.read(path, dtype="float32")
        return cls(data, sample_rate)


# An Array input on a Signal wire receives the samples.
SignalType = Signal.wire_type = ld.register_type(
    ld.DataType(
        "Signal",
        color="#44a88d",
        takes=(ld.Array,),
        load_file=Signal.read,
        file_filter="Audio files (*.wav *.flac *.ogg *.aif *.aiff *.mp3 *.au *.caf);;All files (*)",
    )
)
ld.register_cast(SignalType, ld.Array, lambda signal: signal.samples)
