"""Finds the plugins in a folder and those that installed distributions register."""

import importlib
import logging
import pkgutil
import sys
from collections.abc import Iterator
from importlib.metadata import entry_points
from pathlib import Path

from labdag.graph import CONVERTIBLE, DataType, Node, node_kinds

log = logging.getLogger(__name__)

BUNDLED = Path(__file__).resolve().with_name("plugins")

# The entry point group in which a distribution registers a plugin module or package. The name
# of the entry point is the place of the plugin in the menu.
GROUP = "labdag.plugins"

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
    A plain folder adds no menu. A module whose name starts with an underscore stays out, for
    the base classes and helpers of a plugin.
    """
    names = set()
    for module in pkgutil.iter_modules([str(folder)]):
        names.add(module.name)
        if module.name.startswith("_"):
            continue
        name = f"{package}.{module.name}"
        place = menu + module.name
        yield name, place
        if module.ispkg:
            yield from modules(folder / module.name, name, place + ".")
    for child in sorted(folder.iterdir()):
        if child.name not in names and not child.name.startswith(("_", ".")) and child.is_dir():
            yield from modules(child, f"{package}.{child.name}", menu)


def claim(module, owners: dict[str, tuple[DataType, str]], plugin: str):
    """Records the data types that a module defines, each under the plugin that owns its name.

    Raises ValueError for a type whose name another plugin gave to a type of its own, as two
    types of one name count as the same type on a wire.
    """
    for value in vars(module).values():
        if isinstance(value, DataType) and not value.is_union:
            kind, owner = owners.setdefault(value.name, (value, plugin))
            if kind is not value and owner != plugin:
                raise ValueError(f"{owner} defines another type named {value.name}.")


def load(
    folder: Path = BUNDLED, failed: dict[str, str] | None = None
) -> dict[str, list[type[Node]]]:
    """Imports each plugin and returns the Node classes it defines, by menu place.

    The default folder holds the bundled plugins. Installed distributions can also
    register plugins. A module or node class can set `MENU` to choose its menu path.
    The plugins follow `ORDER`. Given `failed`, records why a plugin did not load by menu place.
    """
    if folder.resolve() == BUNDLED:
        package = "labdag.plugins"
    else:
        sys.path.insert(0, str(folder.parent))
        package = folder.name
    owners = {}
    for name, module in list(sys.modules.items()):
        if (
            name.partition(".")[0] == "labdag"
            and not name.startswith("labdag.plugins.")
            and module is not None
        ):
            claim(module, owners, "labdag")
    plugins = {}
    kinds = {}

    def report(name, place, error):
        log.exception("Plugin %s failed to load", name)
        if failed is not None:
            failed[place] = str(error)

    def add_module(name, place, plugin):
        nonlocal kinds, owners
        converters = CONVERTIBLE.copy()
        try:
            module = importlib.import_module(name)
            classes = [
                cls
                for cls in vars(module).values()
                if isinstance(cls, type) and issubclass(cls, Node) and cls.__module__ == name
            ]
            claimed = owners.copy()
            claim(module, claimed, plugin)
            kinds = node_kinds(classes, kinds)
            owners = claimed
        except Exception as error:
            CONVERTIBLE.clear()
            CONVERTIBLE.update(converters)
            report(name, place, error)
            return None
        menu = getattr(module, "MENU", place)
        plugins.setdefault(menu, [])
        for cls in classes:
            plugins.setdefault(getattr(cls, "MENU", menu), []).append(cls)
        return module

    for name, place in modules(folder, package):
        plugin = ".".join(name.split(".")[:3]) if package == "labdag.plugins" else package
        add_module(name, place, plugin)
    for point in entry_points(group=GROUP):
        module = add_module(point.value, point.name, point.value)
        try:
            for path in getattr(module, "__path__", ()):
                for name, place in modules(Path(path), point.value, point.name + "."):
                    add_module(name, place, point.value)
        except Exception as error:
            report(point.value, point.name, error)

    # A module can already be in the import cache when the loader accepts its types.
    CONVERTIBLE.update(
        {name: kind for name, (kind, _) in owners.items() if kind.convert is not None}
    )

    def rank(plugin):
        top = plugin[0].partition(".")[0]
        return (*ORDER, top).index(top), plugin[0].casefold()

    return dict(sorted(plugins.items(), key=rank))
