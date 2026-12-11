"""Atomic replacement of files."""

import os
from collections.abc import Generator
from contextlib import contextmanager

from PyQt6.QtCore import QIODevice, QSaveFile


@contextmanager
def replacement(path: str | os.PathLike[str]) -> Generator[QSaveFile]:
    """Yields a new file that replaces the file at path when the block ends.

    A block that raises leaves the file at path as it was.
    """
    file = QSaveFile(os.fspath(path))
    if not file.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    yield file
    file.flush()
    # The commit holds the GIL. This sync lets other threads run while the disk takes the data.
    os.fsync(file.handle())
    if not file.commit():
        raise OSError(file.errorString())
