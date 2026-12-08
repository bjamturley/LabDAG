"""Serialize graph topology, file selections, and local input values."""

from __future__ import annotations

import copy
import json
import os
import pathlib
from collections.abc import Iterable
from functools import partial
from typing import TYPE_CHECKING

from labdag import types
from labdag.node import Missing, Node, node_kinds, raise_failure
from labdag.ports import In, Out

if TYPE_CHECKING:
    from labdag.graph import Graph

VERSION = 1


def to_relative_path(path: str, folder: str | os.PathLike[str]) -> str:
    """Store paths inside the graph folder with forward slashes relative to that folder."""
    if not path:
        return path
    absolute = pathlib.PurePath(os.path.abspath(path))
    try:
        return absolute.relative_to(os.path.abspath(folder)).as_posix()
    except ValueError:
        return str(absolute)


def from_relative_path(path: str, folder: str | os.PathLike[str]) -> str:
    """Resolve a relative file path against the saved graph's folder."""
    if not path or pathlib.PurePath(path).is_absolute():
        return path
    return os.path.abspath(os.path.join(folder, path))


def dump(
    graph: Graph, nodes: list[Node] | None = None, folder: str | os.PathLike[str] | None = None
) -> dict:
    """Serialize selected nodes, internal links, local inputs, and relative file paths."""
    nodes = graph.nodes if nodes is None else nodes
    node_kinds(dict.fromkeys(type(node) for node in nodes if not isinstance(node, Missing)))
    index = {node: number for number, node in enumerate(nodes)}

    def place(path):
        return path if folder is None else to_relative_path(path, folder)

    def encoded(node):
        for name, port in node.inputs.items():
            if not port.should_persist or node.values[name] is None or name in node.files:
                continue
            if any(source in index for source, _ in graph.sources(node, name)):
                continue
            kind = port.type
            if not kind.is_union and kind.default is None and kind.encode is None:
                continue
            local = node.values[name]
            value = port.encode(local)
            stored_type = types.value_type(local) if kind.is_union else kind
            if isinstance(value, dict | list) and (
                stored_type is types.Record or not stored_type.encode
            ):
                try:
                    json.dumps(value)
                except (TypeError, ValueError):
                    continue
            if kind is types.Path and isinstance(value, str):
                value = place(value)
            if (kind.encode and not kind.is_union) or isinstance(
                value, bool | int | float | str | dict | list
            ):
                yield name, value

    def described(node):
        if isinstance(node, Missing):
            saved = copy.deepcopy(node.saved)
            files = saved.pop("files", {})
        else:
            saved = {
                "kind": type(node).KIND,
                "stacks": {name: keys.copy() for name, keys in node.stacks.items()},
                "values": dict(encoded(node)),
            }
            if node.locked:
                saved["locked"] = sorted(node.locked)
            files = node.files
        if files:
            saved["files"] = {port: place(path) for port, path in files.items()}
        return saved

    return {
        "version": VERSION,
        "nodes": [described(node) for node in nodes],
        "links": [
            [index[source], out, index[target], port]
            for source, out, target, port in graph.links
            if source in index and target in index
        ],
    }


def load(
    graph: Graph,
    data: dict,
    classes: Iterable[type[Node]],
    folder: str | os.PathLike[str] | None = None,
) -> list[Node]:
    """Restore the serialized nodes and links and return the nodes in their saved order.

    Use the supplied classes to construct nodes. Create a Missing node for each unknown
    kind. If the caller supplies a folder, resolve relative file paths against it.
    """
    version = data.get("version")
    if type(version) is not int or version != VERSION:
        raise ValueError(f"Expected graph format {VERSION}, received {version!r}.")
    kinds = node_kinds(classes)
    ends = {}
    for source, out, target, port in data["links"]:
        ends.setdefault((target, In), []).append(port)
        ends.setdefault((source, Out), []).append(out)

    def place(path):
        return path if folder is None else from_relative_path(path, folder)

    nodes = []
    absent = {}
    for number, saved in enumerate(data["nodes"]):
        kind = saved["kind"]
        if kind not in kinds:
            absent[kind] = None
            inputs, outputs = ends.get((number, In), ()), ends.get((number, Out), ())
            node = Missing(graph, saved, inputs, outputs)
            if "files" in saved:
                node.saved["files"] = {port: place(path) for port, path in saved["files"].items()}
            nodes.append(node)
            continue
        node = graph.create(kinds[kind], saved["stacks"])
        nodes.append(node)
        node.locked.update(saved.get("locked", ()))
        for port, path in saved.get("files", {}).items():
            if node.inputs[port].type.load_file is None or not isinstance(path, str) or not path:
                raise ValueError(f"Invalid file selection for {kind}.{port}.")
            node.files[port] = place(path)
        for port, value in saved["values"].items():
            if node.inputs[port].type == types.Path and isinstance(value, str):
                value = place(value)
            node.values[port] = node.inputs[port].restore(value)
    notice = f"No plugin provides {', '.join(absent)}." if absent else None
    if notice and graph.failed is raise_failure:
        raise_failure(notice)
    links = [(nodes[s], out, nodes[t], port) for s, out, t, port in data["links"]]
    graph.attach(nodes, links)
    for node, saved in zip(nodes, data["nodes"], strict=True):
        if not isinstance(node, Missing):
            for port in saved["values"]:
                graph.changed(node, port)
    if notice:
        # A new scene attaches its message display after the graph loads.
        graph.queue(partial(graph.failed, notice))
    return nodes
