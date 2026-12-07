"""Finds the plugins in a folder and those that installed distributions register."""

import ast
import importlib
import logging
import pkgutil
import re
import shutil
import sys
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution, entry_points, metadata
from itertools import chain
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
    "figures",
    "outputs",
)

# The distribution that holds LabDAG. Each optional bundled plugin has the extra of its name.
DISTRIBUTION = "labdag"


@dataclass(frozen=True)
class Plugin:
    """An optional plugin: a bundled one outside the default categories, or a registered one.

    `name` is the place of the plugin in the menu and the name that `load` takes in `enabled`.
    `extra` names the extra of LabDAG that holds the libraries of a bundled plugin, if it has
    one, and `packages` the distributions of that extra.
    """

    name: str
    title: str
    summary: str
    extra: str | None = None
    packages: tuple[str, ...] = ()

    @property
    def missing(self) -> list[str]:
        """The packages of the plugin that are not installed."""
        return [package for package in self.packages if not is_installed(package)]


def is_installed(package: str) -> bool:
    """Whether a distribution is installed."""
    try:
        distribution(package)
    except PackageNotFoundError:
        return False
    return True


def extras() -> dict[str, tuple[str, ...]]:
    """The extras of LabDAG, each with the distributions it requires."""
    try:
        info = metadata(DISTRIBUTION)
    except PackageNotFoundError:
        return {}
    found = {name: [] for name in info.get_all("Provides-Extra") or ()}
    for requirement in info.get_all("Requires-Dist") or ():
        spec, _, marker = requirement.partition(";")
        if (extra := re.search(r"""extra\s*==\s*['"]([^'"]+)['"]""", marker)) and extra[1] in found:
            found[extra[1]].append(re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", spec)[1])
    return {name: tuple(packages) for name, packages in found.items()}


def describe(path: Path) -> tuple[str | None, str]:
    """The MENU constant and the first line of the docstring of a module, without importing it."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None, ""
    menu = None
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Constant):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id == "MENU":
                    menu = str(statement.value.value)
    summary = (ast.get_docstring(tree) or "").partition("\n")[0]
    return menu, summary


def optional(folder: Path = BUNDLED) -> list[Plugin]:
    """Lists the plugins that a user can turn on.

    The bundled plugins outside the default categories come first, by name, then the plugins
    that installed distributions register.
    """
    found = []
    available = extras() if folder.resolve() == BUNDLED else {}
    for module in sorted(pkgutil.iter_modules([str(folder)]), key=lambda module: module.name):
        name = module.name
        if name in ORDER or name.startswith("_"):
            continue
        path = folder / name / "__init__.py" if module.ispkg else folder / f"{name}.py"
        menu, summary = describe(path)
        title = menu or (name.capitalize() if name.islower() else name)
        extra = name if name in available else None
        found.append(Plugin(name, title, summary, extra, available.get(name, ())))
    for point in entry_points(group=GROUP):
        name = point.name
        title = name.capitalize() if name.islower() else name
        summary = ""
        if (dist := getattr(point, "dist", None)) is not None:
            summary = dist.metadata.get("Summary") or ""
        found.append(Plugin(name, title, summary))
    return found


def install_command(extra: str) -> tuple[list[str], str | None]:
    """The command that installs an extra of LabDAG, with the folder to run it in.

    A checkout that uv manages syncs with the extra and every extra whose packages are already
    present, as a sync removes the packages of the extras it does not name. Any other
    installation adds the extra with pip.
    """
    root = Path(__file__).resolve().parents[1]
    uv = shutil.which("uv")
    if uv and (root / "pyproject.toml").is_file():
        present = [
            name
            for name, packages in extras().items()
            if name == extra or all(is_installed(package) for package in packages)
        ]
        flags = chain.from_iterable(("--extra", name) for name in present)
        return [uv, "sync", *flags], str(root)
    return [sys.executable, "-m", "pip", "install", f"{DISTRIBUTION}[{extra}]"], None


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
    folder: Path = BUNDLED,
    failed: dict[str, str] | None = None,
    enabled: Collection[str] | None = None,
) -> dict[str, list[type[Node]]]:
    """Imports each plugin and returns the Node classes it defines, by menu place.

    The default folder holds the bundled plugins. Installed distributions can also
    register plugins. A module or node class can set `MENU` to choose its menu path.
    The plugins follow `ORDER`. Given `failed`, records why a plugin did not load by menu place.
    Given `enabled`, the names of the optional plugins to load, as `optional` lists them, the
    plugins outside `ORDER` that it leaves out stay out. Without it, every plugin loads.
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

    def wanted(place):
        top = place.partition(".")[0]
        return enabled is None or top in ORDER or top in enabled

    for name, place in modules(folder, package):
        plugin = ".".join(name.split(".")[:3]) if package == "labdag.plugins" else package
        if wanted(place):
            add_module(name, place, plugin)
    for point in entry_points(group=GROUP):
        if not wanted(point.name):
            continue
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
