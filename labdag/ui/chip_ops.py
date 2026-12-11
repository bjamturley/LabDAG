"""Group nodes into chips and manage the chip library."""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING

from PyQt6.QtCore import (
    QPointF,
    QRectF,
)

import labdag as ld
from labdag.types import read_record
from labdag.ui.chips import Chip, Element, chip_file, store
from labdag.ui.items import NodeItem, Note, Port, format_title

if TYPE_CHECKING:
    from labdag.ui.scene import Scene

log = logging.getLogger(__name__)


class ChipOperations:
    def chip_title(self: Scene, name: str) -> str:
        return self.chip_styles.get(name, {}).get("title", name)

    def title(self: Scene, element: Element) -> str:
        """Returns the title of a node or a chip: the one that the user chose, or else its name."""
        if isinstance(element, Chip):
            named = element.name or "Chip"
        else:
            named = getattr(element, "TITLE", None) or format_title(type(element))
        return self.appearance(element).get("title", named)

    def rename(self: Scene, element: Element, text: str):
        with self.edit():
            if text:
                self.styles[element]["title"] = text
            else:
                self.styles[element].pop("title", None)
        if element is self.level:
            self.edited.emit()
        else:
            self.rebuild_later(element)

    def path(self: Scene, element: Element) -> list[Chip]:
        """Lists the chips around a node or a chip, from the one that holds it outward."""
        chips = []
        holder = self.chips.get(element)
        while holder is not None:
            chips.append(holder)
            holder = self.chips.get(holder)
        return chips

    def within(self: Scene, elements: Iterable[Element | Note]) -> list[Element]:
        """Lists the given nodes and chips, and everything inside those chips."""
        elements = set(elements)
        return [
            element
            for element in self.styles
            if element in elements or any(chip in elements for chip in self.path(element))
        ]

    def members(self: Scene, chip: Chip) -> list[ld.Node]:
        """Lists the nodes inside a chip, at any depth, in the order of their places.

        The order runs from left to right and breaks ties from top to bottom.
        The nodes inside a nested chip come at the place of that chip.
        """

        def place(element: Element) -> tuple[float, float]:
            position = self.position(element)
            return position.x(), position.y()

        nodes: list[ld.Node] = []
        # The elements left to visit, the next one last.
        pending: list[Element] = [chip]
        while pending:
            element = pending.pop()
            if isinstance(element, Chip):
                held = [inner for inner, holder in self.chips.items() if holder is element]
                pending.extend(sorted(held, key=place)[::-1])
            else:
                nodes.append(element)
        return nodes

    def exposed(self: Scene, chip: Chip) -> list[tuple[ld.Node, str]]:
        """Lists the ports that a chip shows, in the order of the nodes inside it.

        A chip shows each port that has a handle on its node, and that has no link or has a
        link to a node outside the chip.
        """
        inside = self.members(chip)
        members = set(inside)
        exposed: list[tuple[ld.Node, str]] = []
        for node in inside:
            hidden = self.graph.hidden_ports(node)
            for name, port in node.inputs.items():
                if port.beside or name in hidden:
                    continue
                sources = self.graph.sources(node, name)
                if (not sources and name not in node.locked) or any(source not in members for source, _ in sources):
                    exposed.append((node, name))
            for name in node.outputs:
                if name in hidden:
                    continue
                links = self.graph.outgoing_links(node, name)
                if (not links and name not in node.locked) or any(target not in members for _, _, target, _ in links):
                    exposed.append((node, name))
        return exposed

    def handle(self: Scene, node: ld.Node, port: str) -> Port | None:
        """Finds the handle of a port at the level that the canvas shows.

        The handle sits on the item of the node, or on the item of the chip that holds the node
        and shows the port.
        """
        element: Element = node
        while (parent := self.chips.get(element)) is not self.level:
            if parent is None:
                return None
            element = parent
        return self.node_items[element].ports.get((node, port))

    def selected_nodes(self: Scene) -> list[Element]:
        return [item.node for item in self.selectedItems() if isinstance(item, NodeItem)]

    def selected_notes(self: Scene) -> list[Note]:
        return [item for item in self.selectedItems() if isinstance(item, Note)]

    def is_selection_joined(self: Scene) -> bool:
        """Returns whether the selection holds two items or more that links join into one group."""
        picked = set(self.selected_nodes())
        if len(picked) <= 1:
            return False
        home = {node: element for node in self.graph.nodes for element in [node, *self.path(node)] if element in picked}
        neighbors: dict[Element, set[Element]] = {element: set() for element in picked}
        for source, _, target, _ in self.graph.links:
            if source in home and target in home:
                neighbors[home[source]].add(home[target])
                neighbors[home[target]].add(home[source])
        start = next(iter(picked))
        reached, frontier = {start}, [start]
        while frontier:
            for element in neighbors[frontier.pop()] - reached:
                reached.add(element)
                frontier.append(element)
        return len(reached) == len(picked)

    def chip_to_save(self: Scene) -> Chip | None:
        """Finds the chip to save: the one selected item, or else the level of the canvas."""
        picked = self.selected_nodes()
        if len(picked) == 1 and isinstance(chip := picked[0], Chip):
            return chip
        return self.level

    def chip(self: Scene):
        """Moves the selected nodes, chips, and notes into a new chip, which takes their place."""
        nodes = self.selected_nodes()
        frame = QRectF()
        for node in nodes:
            frame |= self.node_items[node].sceneBoundingRect()
        with self.edit():
            chip = self.create_chip(nodes, None, self.selected_notes())
            size = self.node_items[chip].boundingRect().size()
            self.node_items[chip].setPos(frame.center() - QPointF(size.width(), size.height()) / 2)

    def create_chip(self: Scene, elements: Collection[Element], name: str | None, notes: Iterable[Note] = ()) -> Chip:
        """Moves nodes, chips, and notes of the canvas into a new chip, and selects the chip.

        A name links the chip to its library configuration.
        """
        chip = Chip(name)
        with self.edit():
            self.hold(chip)
            contents = set(self.within(elements))
            for tie in self.ties:
                if tie.level is self.level and all(
                    source in contents and target in contents for source, _, target, _ in tie.links
                ):
                    tie.level = chip
            for note in notes:
                note.level = chip
            for element in elements:
                self.chips[element] = chip
                self.node_items[element].hide()
            self.place(chip, QPointF())
        self.clearSelection()
        self.node_items[chip].setSelected(True)
        self.rewire()
        self.edited.emit()
        return chip

    def enter(self: Scene, chip: Chip | None):
        """Shows the inside of a chip on the canvas. Without a chip, shows the top level."""
        self.clear_file_previews()
        try:
            for element, item in self.node_items.items():
                if isinstance(element, Chip) and self.chips.get(element) is chip:
                    self.place(element, item.pos())
            self.arrange(chip)
        except Exception as error:
            log.exception("Could not show chip contents")
            self.failed.emit(f"Could not show chip contents: {error}")
            return
        self.clearSelection()
        self.level = chip
        for element, item in self.node_items.items():
            item.setVisible(self.chips.get(element) is chip)
        self.rewire()
        self.entered.emit()

    def save_chip(self: Scene, chip: Chip, name: str, display_name: str | None = None):
        """Saves the contents of a chip to the library under a name."""
        self.graph.flush(should_limit_to_pending=True)
        held: list[Element | Note] = [element for element, holder in self.chips.items() if holder is chip]
        held += [note for note in self.notes if note.level is chip]
        style = self.chip_styles.get(name, {}).copy()
        if display_name is not None and display_name != name:
            style["title"] = display_name
        if name not in self.chip_styles and (color := self.appearance(chip).get("color")):
            style["color"] = color
        try:
            path = chip_file(name)
            saved = self.dump(held, chip, folder=path.parent)
            if style:
                saved["appearance"] = style
            store(path, saved)
        except (OSError, ValueError) as error:
            log.exception("Chip %s failed to save", name)
            self.failed.emit(f"{name} did not save: {error}")
            return
        is_new = name not in self.chip_styles
        self.chip_styles[name] = style
        if name != chip.name:
            if is_new:
                self.styles[chip].pop("color", None)
            chip.name = name
            self.styles[chip].pop("title", None)
            self.edited.emit()
            self.rebuild(chip)

    def style_chip(self: Scene, name: str, **changes: object):
        """Updates the appearance of a saved chip and refreshes its copies on the canvas."""
        try:
            path = chip_file(name)
            saved = read_record(path)
            style = saved.get("appearance", {}) | changes
            saved["appearance"] = style
            store(path, saved)
        except (OSError, ValueError) as error:
            log.exception("Chip %s failed to update", name)
            self.failed.emit(f"{name} did not update: {error}")
            return
        self.chip_styles[name] = style
        for chip, item in self.node_items.items():
            if isinstance(chip, Chip) and chip.name == name:
                self.place(chip, item.pos())
        self.rewire()

    def delete_chip(self: Scene, name: str):
        """Deletes a library chip and keeps the titles of its copies on the canvas."""
        try:
            chip_file(name).unlink()
        except (OSError, ValueError) as error:
            log.exception("Chip %s failed to delete", name)
            self.failed.emit(f"{name} did not delete: {error}")
            return
        for chip in [element for element in self.styles if isinstance(element, Chip)]:
            if chip.name == name:
                self.styles[chip].update(self.appearance(chip))
                self.styles[chip].setdefault("title", name)
                chip.name = None
                self.edited.emit()
        self.chip_styles.pop(name, None)

    def insert_chip(self: Scene, name: str, position: QPointF):
        """Inserts a copy of a library chip at a position and selects it."""
        try:
            path = chip_file(name)
            saved = read_record(path)
            self.insert(saved, position, chip_name=name, folder=path.parent)
        except Exception as error:
            log.exception("Chip %s failed to load", name)
            self.failed.emit(f"{name} did not load: {error}")
