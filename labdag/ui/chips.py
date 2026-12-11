"""Chips, the files that configure them, and the folder that keeps those files."""

from __future__ import annotations

import json
import pathlib
import re
import shutil
from tempfile import TemporaryDirectory

from PyQt6.QtCore import QIODevice, QSaveFile, QStandardPaths

import labdag as ld

BUNDLED = pathlib.Path(__file__).parents[1] / "chips"
CHIPS = (
    pathlib.Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation))
    / "LabDAG"
    / "chips"
)


class Chip:
    """A group of nodes and chips that the canvas shows as one node.

    The chip shows each port of the nodes inside it that has no link, or that has a link to a
    node outside the chip. A named chip keeps its own copy of a library configuration.
    """

    def __init__(self, name: str | None):
        self.name = name


# A node or a chip: what the canvas shows as one item.
Element = ld.Node | Chip


def in_library(path: str | pathlib.Path) -> bool:
    """Tells whether a file sits inside the folder of chip configurations."""
    return pathlib.Path(path).resolve().is_relative_to(CHIPS.resolve())


def configurations() -> dict[str, pathlib.Path]:
    """Finds the chip configurations, and gives the file of each by the name of its chip."""
    if not CHIPS.is_dir():
        CHIPS.parent.mkdir(parents=True, exist_ok=True)
        # Copy the examples before another editor can open the new library.
        with TemporaryDirectory(dir=CHIPS.parent) as staging:
            library = pathlib.Path(staging) / "chips"
            library.mkdir()
            for example in BUNDLED.glob("*.dag"):
                shutil.copyfile(example, library / example.name)
            try:
                library.rename(CHIPS)
            except OSError:
                if not CHIPS.is_dir():
                    raise
    files = sorted(CHIPS.rglob("*.dag"), key=lambda file: file.stem.lower())
    return {file.stem: file for file in files if in_library(file)}


def chip_file(name: str) -> pathlib.Path:
    """Resolve a chip name to a file inside the chip library."""
    if not name or name in {".", ".."} or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        raise ValueError("Use a filename without directory or reserved characters.")
    path = configurations().get(name, CHIPS / f"{name}.dag")
    if not in_library(path):
        raise ValueError("The chip file must stay inside the chips folder.")
    return path


def store(path: str | pathlib.Path, data: dict):
    """Write JSON to the chosen file atomically."""
    text = json.dumps(data, indent=2).encode("utf-8")
    file = QSaveFile(str(path))
    if not file.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    if file.write(text) != len(text) or not file.commit():
        raise OSError(file.errorString())
