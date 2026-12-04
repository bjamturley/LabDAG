"""Finds the plugins in a folder."""

import importlib
import logging
import pkgutil
import sys
from collections.abc import Iterator
from pathlib import Path

from labdag.graph import Node

log = logging.getLogger(__name__)

# The plugins that come first, in order. The others follow by name.
ORDER = (
    "values",
    "objects",
    "geometry",
    "generators",
    "functions",
    "logic",
    "events",
    "system",
    "networking",
    "table",
    "figures",
    "outputs",
)


def modules(folder: Path, package: str, menu: str = "") -> Iterator[tuple[str, str]]:
    """Names each module and package under a folder, with its place in the menu.

    A package holds its modules as a menu below its own, so its place is "<package>.<module>".
    A plain folder adds no menu.
    """
    names = set()
    for module in pkgutil.iter_modules([str(folder)]):
        names.add(module.name)
        name = f"{package}.{module.name}"
        place = menu + module.name
        yield name, place
        if module.ispkg:
            yield from modules(folder / module.name, name, place + ".")
    for child in sorted(folder.iterdir()):
        if child.name not in names and not child.name.startswith(("_", ".")) and child.is_dir():
            yield from modules(child, f"{package}.{child.name}", menu)


def load(folder: Path) -> dict[str, list[type[Node]]]:
    """Imports each plugin under a folder and returns the Node classes it defines, by menu place.

    A module or an individual node can set `MENU` to choose its menu path.
    The plugins come in the order of `ORDER`.
    """
    sys.path.insert(0, str(folder.parent))
    plugins = {}
    for name, place in modules(folder, folder.name):
        try:
            module = importlib.import_module(name)
        except Exception:
            log.exception("Plugin %s failed to load", name)
            continue
        menu = getattr(module, "MENU", place)
        plugins.setdefault(menu, [])
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, Node) and value.__module__ == name:
                plugins.setdefault(getattr(value, "MENU", menu), []).append(value)

    def rank(plugin):
        top = plugin[0].partition(".")[0]
        return (*ORDER, top).index(top), plugin[0]

    return dict(sorted(plugins.items(), key=rank))
