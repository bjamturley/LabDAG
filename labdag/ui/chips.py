"""Chips, the files that configure them, and the folder that keeps those files."""

from __future__ import annotations

import json
import pathlib
import re
import shutil
from tempfile import TemporaryDirectory

from PyQt6.QtCore import QStandardPaths

import labdag as ld
from labdag.files import replacement

# The chip configurations that come with LabDAG.
BUNDLED = pathlib.Path(__file__).parents[1] / "chips"
# The folder of the chip configurations of the user.
CHIPS = (
    pathlib.Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation))
    / "LabDAG"
    / "chips"
)
# The characters that Windows forbids in a file name, and the control characters.
RESERVED = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
# The spaces that indent each level of a chip file.
JSON_INDENT = 2


class Chip:
    """A group of nodes and chips that the canvas shows as one node.

    The chip shows each port of the nodes inside it that has no wire, or that has a wire to a
    node outside the chip. A named chip keeps its own copy of a library configuration.
    """

    def __init__(self, name: str | None):
        self.name = name


# A node or a chip: what the canvas shows as one item.
Element = ld.Node | Chip


def is_in_library(path: str | pathlib.Path) -> bool:
    """Returns whether a file sits inside the folder of chip configurations."""
    return pathlib.Path(path).resolve().is_relative_to(CHIPS.resolve())


def list_configurations() -> dict[str, pathlib.Path]:
    """Lists the chip configurations, and gives the file of each by the name of its chip.

    Without a library folder, creates one that holds the bundled examples.
    """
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
    return {file.stem: file for file in files if is_in_library(file)}


def find_chip_file(name: str) -> pathlib.Path:
    """Returns the file of a chip name inside the chip library."""
    if not name or name in {".", ".."} or RESERVED.search(name):
        raise ValueError("Use a filename without directory or reserved characters.")
    path = list_configurations().get(name, CHIPS / f"{name}.dag")
    if not is_in_library(path):
        raise ValueError("The chip file must stay inside the chips folder.")
    return path


def store(path: str | pathlib.Path, saved_graph: dict):
    """Writes the saved graph of a canvas or a chip to a file as JSON, atomically."""
    with replacement(path) as file:
        file.write(json.dumps(saved_graph, indent=JSON_INDENT).encode("utf-8"))
