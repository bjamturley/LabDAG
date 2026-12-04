"""Audio clips with a sample rate and one or more channels."""

import math
from dataclasses import dataclass

import numpy as np

from labdag.graph import Array, DataType

SAMPLE_RATE = 48000


def samples(value):
    data = value.samples if isinstance(value, Audio) else np.asarray(value)
    if data.ndim not in (1, 2) or data.dtype.kind not in "fiu" or data.shape[1:] == (0,):
        raise ValueError("Audio requires real samples in a mono or frames-by-channels array.")
    return np.asarray(data, dtype=np.float32)


def rate(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    return value


def source_rate(sound, array_rate=SAMPLE_RATE):
    """Use the clip's sample rate or the supplied rate for a plain array."""
    return sound.sample_rate if isinstance(sound, Audio) else rate(array_rate)


@dataclass(eq=False)
class Audio:
    """A clip of mono samples or a frames-by-channels array at a rate in hertz."""

    samples: np.ndarray
    sample_rate: float

    def __post_init__(self):
        self.samples = samples(self.samples)
        self.sample_rate = rate(self.sample_rate)

    def __str__(self):
        channels = 1 if self.samples.ndim == 1 else self.samples.shape[1]
        return (
            f"{len(self.samples)} frames, {channels} channel{'s' if channels != 1 else ''}, "
            f"{self.sample_rate:g} Hz"
        )

    @classmethod
    def read(cls, path):
        import soundfile as sf

        data, sample_rate = sf.read(path, dtype="float32")
        return cls(data, sample_rate)


AudioType = Audio.wire_type = DataType(
    "Audio",
    color="#44a88d",
    takes=(Array,),
    load_file=Audio.read,
    file_filter="Audio files (*.wav *.flac *.ogg *.aif *.aiff *.mp3 *.au *.caf);;All files (*)",
)
