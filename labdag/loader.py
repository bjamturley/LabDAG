"""Finds the plugins in a folder and those that installed distributions register."""

from __future__ import annotations

import ast
import importlib
import logging
import pathlib
import pkgutil
import re
import shutil
import sys
import sysconfig
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from importlib.machinery import PathFinder
from importlib.metadata import PackageNotFoundError, distribution, entry_points, metadata
from itertools import chain
from types import ModuleType

from labdag.node import Node, index_node_kinds
from labdag.types import DataType, TypeNameConflictError, guard_registrations
from labdag.ui import guard_ui_registrations

log = logging.getLogger(__name__)

# The plugin folder that ships with LabDAG.
BUNDLED = pathlib.Path(__file__).resolve().with_name("plugins")

# The subfolder of a plugin folder that holds the built-in plugins, which always load. Each
# module or package beside it is an optional plugin.
DEFAULT = "default"

# The entry point group in which a distribution registers a plugin module or package. The name
# of the entry point is the place of the plugin in the menu.
GROUP = "labdag.plugins"

# The order of the built-in plugin menus. The other menus follow by name.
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
    """An optional plugin: a module or package beside the default folder, or a registered one.

    `name` is the place of the plugin in the menu and the name that `load` takes in `enabled`.
    `module` is the import name of the plugin. `extra` names the extra of LabDAG that holds
    the libraries of a bundled plugin, if it has one, and `packages` the distributions of
    that extra.
    """

    name: str
    module: str
    title: str
    summary: str
    extra: str | None = None
    packages: tuple[str, ...] = ()

    @property
    def missing(self) -> list[str]:
        """The packages of the plugin that the environment lacks."""
        return [package for package in self.packages if not is_installed(package)]


def is_installed(package: str) -> bool:
    """Returns whether a distribution is installed."""
    try:
        distribution(package)
    except PackageNotFoundError:
        return False
    return True


def read_extras() -> dict[str, tuple[str, ...]]:
    """Returns the extras of LabDAG, each with the distributions it requires."""
    try:
        labdag_metadata = metadata(DISTRIBUTION)
    except PackageNotFoundError:
        return {}
    found = {name: [] for name in labdag_metadata.get_all("Provides-Extra") or ()}
    for requirement in labdag_metadata.get_all("Requires-Dist") or ():
        # The name of the distribution, then the first extra in its environment marker.
        dependency = re.match(r"""\s*([A-Za-z0-9][A-Za-z0-9._-]*)[^;]*;.*?extra\s*==\s*['"]([^'"]+)['"]""", requirement)
        if dependency and dependency[2] in found:
            found[dependency[2]].append(dependency[1])
    return {name: tuple(packages) for name, packages in found.items()}


def format_menu_title(name: str) -> str:
    """Capitalizes a lowercase plugin or module name for a menu. A name with a capital keeps its case."""
    return name.capitalize() if name.islower() else name


def describe_module(path: pathlib.Path) -> tuple[str | None, str]:
    """Reads the MENU constant and the first docstring line of a module from its source file."""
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


def find_package_name(folder: pathlib.Path) -> str:
    """Returns the import name of a plugin folder."""
    return "labdag.plugins" if folder.resolve() == BUNDLED else folder.name


def list_optional_plugins(folder: pathlib.Path = BUNDLED) -> list[Plugin]:
    """Lists the plugins that a user can turn on.

    The modules and packages beside the default folder come first, by name, then the plugins
    that installed distributions register.
    """
    found = []
    package = find_package_name(folder)
    available = read_extras() if folder.resolve() == BUNDLED else {}
    for module in sorted(pkgutil.iter_modules([str(folder)]), key=lambda module: module.name):
        name = module.name
        if name == DEFAULT or name.startswith("_"):
            continue
        path = folder / name / "__init__.py" if module.ispkg else folder / f"{name}.py"
        menu, summary = describe_module(path)
        title = menu or format_menu_title(name)
        extra = name if name in available else None
        packages = available.get(name, ())
        found.append(Plugin(name, f"{package}.{name}", title, summary, extra, packages))
    for point in entry_points(group=GROUP):
        summary = ""
        if point.dist is not None and "Summary" in point.dist.metadata:
            summary = point.dist.metadata["Summary"]
        found.append(Plugin(point.name, point.value, format_menu_title(point.name), summary))
    return found


def build_install_command(extra: str) -> tuple[list[str], str | None]:
    """Returns the command that installs an extra of LabDAG and the folder to run it in.

    A checkout that uv manages syncs with the extra and every extra whose packages are already
    present, as a sync removes the packages of the extras it does not name. Any other
    installation adds the extra with pip.
    """
    root = pathlib.Path(__file__).resolve().parents[1]
    uv = shutil.which("uv")
    if uv and (root / "pyproject.toml").is_file():
        present = [
            name
            for name, packages in read_extras().items()
            if name == extra or all(is_installed(package) for package in packages)
        ]
        flags = chain.from_iterable(("--extra", name) for name in present)
        return [uv, "sync", *flags], str(root)
    return [sys.executable, "-m", "pip", "install", f"{DISTRIBUTION}[{extra}]"], None


def walk_modules(folder: pathlib.Path, package: str, menu: str = "") -> Iterator[tuple[str, str]]:
    """Names each module and package under a folder, with its place in the menu.

    A package holds its modules as a menu below its own, so its place is "<package>.<module>".
    The walk yields a package before its modules. It skips each module whose name starts with an
    underscore, as those hold the base classes and helpers of a plugin.
    """
    levels = [(folder, package, menu, pkgutil.iter_modules([str(folder)]))]
    while levels:
        parent, parent_name, parent_place, found = levels[-1]
        module = next(found, None)
        if module is None:
            levels.pop()
        elif not module.name.startswith("_"):
            name = f"{parent_name}.{module.name}"
            place = parent_place + module.name
            yield name, place
            if module.ispkg:
                inner = parent / module.name
                levels.append((inner, name, place + ".", pkgutil.iter_modules([str(inner)])))


def claim_types(module: ModuleType, owners: dict[str, tuple[DataType, str]], plugin: str):
    """Records the data types that a module defines, each under the plugin that owns its name.

    Raises ValueError for a type whose name another plugin gave to a type of its own, as two
    types of one name count as the same type on a wire.
    """
    for value in vars(module).values():
        if isinstance(value, DataType) and not value.is_union:
            wire_type, owner = owners.setdefault(value.name, (value, plugin))
            if wire_type is not value and owner != plugin:
                raise TypeNameConflictError(value.name)


def load(
    folder: pathlib.Path = BUNDLED,
    failed: dict[str, str] | None = None,
    enabled: Collection[str] | None = None,
) -> dict[str, list[type[Node]]]:
    """Imports each plugin and returns the Node classes of each menu place.

    The `default` folder below `folder` holds the built-in plugins, which always load. An
    optional plugin, as `list_optional_plugins` lists them, loads when `enabled` names it.
    Without `enabled`, every plugin loads. A module or node class can set `MENU` to choose its
    menu path. The menus follow `ORDER`. Given `failed`, records under each menu place why its
    plugin did not load.
    """
    if folder.resolve() != BUNDLED:
        sys.path.insert(0, str(folder.parent))
    owners = {}
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] == "labdag" and not name.startswith("labdag.plugins.") and module is not None:
            claim_types(module, owners, "labdag")
    plugins = {}
    kinds = {}
    available = list_optional_plugins(folder)
    package = find_package_name(folder)
    plugin_roots = {"labdag", package.partition(".")[0]}
    plugin_roots.update(plugin.module.partition(".")[0] for plugin in available)
    local_root = folder.resolve()
    if local_root != BUNDLED:
        local_root = local_root.parent
    libraries = {
        pathlib.Path(sysconfig.get_path(name)).resolve() for name in ("purelib", "platlib", "stdlib", "platstdlib")
    }

    def add_module(name: str, place: str, plugin: str) -> ModuleType | None:
        nonlocal kinds, owners
        loaded = set(sys.modules)
        try:
            with guard_registrations(), guard_ui_registrations():
                module = importlib.import_module(name)
                classes = [
                    cls
                    for cls in vars(module).values()
                    if isinstance(cls, type) and issubclass(cls, Node) and cls.__module__ == name
                ]
                claimed = owners.copy()
                claim_types(module, claimed, plugin)
                kinds = index_node_kinds(classes, kinds)
                owners = claimed
        except Exception as error:
            # Drop the plugin modules that this import added, so a later import runs them again
            # and repeats the type and widget registrations that the scopes rolled back. Modules
            # of installed libraries stay imported.
            imported = sys.modules.keys() - loaded
            spec = PathFinder.find_spec(plugin.partition(".")[0])
            package_dirs = [
                pathlib.Path(path).resolve() for path in (spec.submodule_search_locations if spec else ()) or ()
            ]
            for imported_name in sorted(imported, key=len, reverse=True):
                if imported_name.partition(".")[0] not in plugin_roots:
                    origin = getattr(sys.modules[imported_name], "__file__", None)
                    if not origin or not origin.endswith((".py", ".pyc")):
                        continue
                    file = pathlib.Path(origin).resolve()
                    if not any(file.is_relative_to(directory) for directory in package_dirs) and (
                        not file.is_relative_to(local_root)
                        or any(file.is_relative_to(library) for library in libraries)
                    ):
                        continue
                dropped = sys.modules.pop(imported_name)
                parent_name, _, attr = imported_name.rpartition(".")
                package_module = sys.modules.get(parent_name)
                if package_module and vars(package_module).get(attr) is dropped:
                    delattr(package_module, attr)
            message = str(error)
            if isinstance(error, TypeNameConflictError) and error.name in owners:
                owner = owners[error.name][1]
                message = f"{owner} defines another type named {error.name}."
            log.exception("Plugin %s failed to load: %s", name, message)
            if failed is not None:
                failed[place] = message
            return None
        if failed is not None:
            failed.pop(place, None)
        menu = getattr(module, "MENU", place)
        plugins.setdefault(menu, [])
        for cls in classes:
            plugins.setdefault(getattr(cls, "MENU", menu), []).append(cls)
        return module

    built_in = f"{package}.{DEFAULT}"
    for name, place in walk_modules(folder / DEFAULT, built_in):
        add_module(name, place, built_in)
    for plugin in available:
        if enabled is not None and plugin.name not in enabled:
            continue
        module = add_module(plugin.module, plugin.name, plugin.module)
        for path in getattr(module, "__path__", ()):
            for name, place in walk_modules(pathlib.Path(path), plugin.module, plugin.name + "."):
                add_module(name, place, plugin.module)

    def rank(menu: str) -> tuple[int, str]:
        top = menu.partition(".")[0]
        return (*ORDER, top).index(top), menu.casefold()

    return {menu: plugins[menu] for menu in sorted(plugins, key=rank)}
