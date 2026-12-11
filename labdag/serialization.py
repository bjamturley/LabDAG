"""Serialize graph topology, file selections, and local input values."""

from __future__ import annotations

import copy
import json
import os
import pathlib
from collections.abc import Iterable, Iterator
from functools import partial
from typing import TYPE_CHECKING

from labdag import types
from labdag.node import Missing, Node, index_node_kinds, raise_failure
from labdag.ports import In, Out

if TYPE_CHECKING:
    from labdag.graph import Graph

# The graph format that dump writes and load accepts.
VERSION = 1


def to_relative_path(path: str, folder: str | os.PathLike[str] | None) -> str:
    """Returns a path inside the graph folder relative to that folder with forward slashes.

    Returns any other path as an absolute path.
    """
    if folder is None or not path:
        return path
    absolute = pathlib.Path(os.path.normpath(pathlib.Path(path).absolute()))
    try:
        return absolute.relative_to(os.path.normpath(pathlib.Path(folder).absolute())).as_posix()
    except ValueError:
        return str(absolute)


def from_relative_path(path: str, folder: str | os.PathLike[str] | None) -> str:
    """Resolve a relative file path against the saved graph's folder."""
    if folder is None or not path or pathlib.PurePath(path).is_absolute():
        return path
    return os.path.normpath(pathlib.Path(folder, path).absolute())


def dump(graph: Graph, nodes: list[Node] | None = None, folder: str | os.PathLike[str] | None = None) -> dict:
    """Serialize selected nodes, internal wires, local inputs, and relative file paths."""
    nodes = graph.nodes if nodes is None else nodes
    # Raises for a class without a plugin-qualified KIND and for two classes that share a KIND.
    index_node_kinds(dict.fromkeys(type(node) for node in nodes if not isinstance(node, Missing)))
    index = {node: number for number, node in enumerate(nodes)}

    def encode_inputs(node: Node) -> Iterator[tuple[str, object]]:
        for name, port in node.inputs.items():
            if not port.should_persist or node.values[name] is None or name in node.files:
                continue
            if any(source in index for source, _ in graph.find_sources(node, name)):
                continue
            try:
                value = port.encode(node.values[name])
                json.dumps(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Cannot save {node.KIND}.{name}: {error}") from error
            if port.type is types.Path and isinstance(value, str):
                value = to_relative_path(value, folder)
            yield name, value

    def dump_node(node: Node) -> dict:
        if isinstance(node, Missing):
            saved = copy.deepcopy(node.saved)
            files = saved.pop("files", {})
        else:
            saved = {
                "kind": type(node).KIND,
                "stacks": {name: keys.copy() for name, keys in node.stacks.items()},
                "values": dict(encode_inputs(node)),
            }
            if node.locked:
                saved["locked"] = sorted(node.locked)
            files = node.files
        if files:
            saved["files"] = {port: to_relative_path(path, folder) for port, path in files.items()}
        return saved

    return {
        "version": VERSION,
        "nodes": [dump_node(node) for node in nodes],
        "wires": [
            [index[source], out, index[target], port]
            for source, out, target, port in graph.wires
            if source in index and target in index
        ],
    }


def load(
    graph: Graph,
    saved_graph: dict,
    classes: Iterable[type[Node]],
    folder: str | os.PathLike[str] | None = None,
) -> list[Node]:
    """Restore the serialized nodes and wires and return the nodes in their saved order.

    Use the supplied classes to construct nodes. Create a Missing node for each unknown
    kind. If the caller supplies a folder, resolve relative file paths against it.
    """
    version = saved_graph.get("version")
    if type(version) is not int or version != VERSION:
        raise ValueError(f"Expected graph format {VERSION}, received {version!r}.")
    kinds = index_node_kinds(classes)
    ends = {}
    for source, out, target, port in saved_graph["wires"]:
        ends.setdefault((target, In), []).append(port)
        ends.setdefault((source, Out), []).append(out)

    nodes = []
    absent = {}
    for number, saved in enumerate(saved_graph["nodes"]):
        kind = saved["kind"]
        if kind not in kinds:
            absent[kind] = None
            inputs, outputs = ends.get((number, In), ()), ends.get((number, Out), ())
            node = Missing(graph, saved, inputs, outputs)
            if "files" in saved:
                node.saved["files"] = {port: from_relative_path(path, folder) for port, path in saved["files"].items()}
            nodes.append(node)
            continue
        node = graph.create(kinds[kind], saved["stacks"])
        nodes.append(node)
        node.locked.update(saved.get("locked", ()))
        for port, path in saved.get("files", {}).items():
            if node.inputs[port].type.load_file is None or not isinstance(path, str) or not path:
                raise ValueError(f"Invalid file selection for {kind}.{port}.")
            node.files[port] = from_relative_path(path, folder)
        for port, stored in saved["values"].items():
            value = stored
            if node.inputs[port].type is types.Path and isinstance(value, str):
                value = from_relative_path(value, folder)
            node.values[port] = node.inputs[port].restore(value)
    notice = f"No plugin provides {', '.join(absent)}." if absent else None
    if notice and graph.failed is raise_failure:
        raise_failure(notice)
    wires = [(nodes[source], out, nodes[target], port) for source, out, target, port in saved_graph["wires"]]
    graph.attach(nodes, wires)
    for node, saved in zip(nodes, saved_graph["nodes"], strict=True):
        if not isinstance(node, Missing):
            for port in saved["values"]:
                graph.changed(node, port)
    if notice:
        # A new scene attaches its message display after the graph loads.
        graph.queue(partial(graph.failed, notice))
    return nodes
