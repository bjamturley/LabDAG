"""Undo and redo canvas edits with snapshots."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from PyQt6.QtCore import (
    QPointF,
)

import labdag as ld
from labdag.ui.chips import Chip

if TYPE_CHECKING:
    from labdag.ui.scene import Scene

# The number of edits that `undo` can take back.
UNDOS = 100
# Marks a part of the canvas that one side of an edit lacks.
ABSENT = object()


def differences(before: dict, after: dict) -> dict:
    """Lists the parts that differ between two states of the canvas, with both values of each."""
    changes = {}
    for key in before | after:
        old, new = before.get(key, ABSENT), after.get(key, ABSENT)
        # An input holds the same object while its value stays.
        is_changed = old is not new if key[1] == "value" else old != new
        if is_changed:
            changes[key] = old, new
    return changes


class History:
    def state(self: Scene) -> dict:
        """Describes each part of the canvas that an edit changes.

        The parts are the look, the place, and the chip of each node and of each chip, the
        stacks, the files, the locks, and the own value of each unwired input of each node,
        the links, the ties, and the notes.
        """
        ties = {tie: (dict(tie.links), tie.x(), tie.y(), tie.level) for tie in self.ties}
        notes = {note: (dict(note.look), note.x(), note.y(), note.level) for note in self.notes}
        state = {
            (None, "links"): tuple(self.graph.links),
            (None, "ties"): ties,
            (None, "notes"): notes,
        }
        for element, look in self.styles.items():
            position = self.position(element)
            state[element, "look"] = dict(look)
            state[element, "place"] = position.x(), position.y()
            state[element, "chip"] = self.chips.get(element)
            if isinstance(element, Chip):
                state[element, "name"] = element.name
                continue
            state[element, "stacks"] = {name: tuple(keys) for name, keys in element.stacks.items()}
            state[element, "files"] = dict(element.files)
            state[element, "locked"] = frozenset(element.locked)
            for port, value in element.values.items():
                if port not in element.files and not self.graph.sources(element, port):
                    state[element, "value", port] = value
        return state

    def begin(self: Scene) -> bool:
        """Starts an edit that `commit` ends. Returns False inside another edit, which it joins."""
        if self.edit_start_state is not None:
            return False
        self.edit_start_state = self.state()
        return True

    def commit(self: Scene):
        """Ends an edit and keeps what it changed, for `undo`."""
        self.prune_ties()
        before, self.edit_start_state = self.edit_start_state, None
        if before is None:
            return
        self.record(differences(before, self.state()))

    @contextmanager
    def edit(self: Scene) -> Generator[None]:
        """Keeps what the edit inside changes, for `undo`."""
        outermost = self.begin()
        try:
            yield
        finally:
            if outermost:
                self.commit()

    def record(self: Scene, changes: dict):
        """Keeps the parts that an edit changed, with the value of each before and after."""
        if changes:
            self.undos.append(changes)
            del self.undos[:-UNDOS]
            self.redos.clear()

    def undo(self: Scene):
        """Takes back the latest edit."""
        if self.undos and self.edit_start_state is None:
            self.redos.append(self.undos.pop())
            self.restore(self.redos[-1], 0)

    def redo(self: Scene):
        """Makes the edit that `undo` took back last."""
        if self.redos and self.edit_start_state is None:
            self.undos.append(self.redos.pop())
            self.restore(self.undos[-1], 1)

    def restore(self: Scene, changes: dict, side: int):
        """Gives each part that an edit changed the value it had before or after the edit.

        A node or a chip that this side lacks leaves the canvas, and one that it has returns,
        selected. The links stay as they are, with a message, if those of this side close a
        loop or join ports whose types disagree by now.
        """
        target = {key: values[side] for key, values in changes.items()}
        looks = {key[0]: look for key, look in target.items() if key[1] == "look"}
        self.discard([element for element, look in looks.items() if look is ABSENT])
        returned = [element for element, look in looks.items() if look is not ABSENT and element not in self.styles]
        self.graph.readmit([element for element in returned if isinstance(element, ld.Node)], [])
        for element in returned:
            self.styles[element] = {}
        # A node that returns kept its stacks, its files, its locks, and its values.
        kept = {key: value for key, value in target.items() if value is not ABSENT and key[0] in self.styles}
        # The elements whose canvas items the restore builds again.
        rebuilt = set(returned)
        for (node, part, *_), stacks in kept.items():
            if part == "stacks" and node not in returned:
                self.restack(node, stacks)
                rebuilt.add(node)
        if (None, "links") in target:
            links, others = list(target[None, "links"]), changes[None, "links"][1 - side]
            if tuple(self.graph.links) != others:
                # The links changed after the edit. The current links stay, except those that the
                # other side has and this side lacks, and the links of this side return.
                links = [link for link in self.graph.links if link in links or link not in others]
                links += [link for link in target[None, "links"] if link not in links]
            try:
                self.graph.adopt(links)
            except ValueError as error:
                self.failed.emit(str(error))
        for (element, part, *port), value in kept.items():
            if part == "place":
                if element in self.node_items:
                    self.node_items[element].setPos(*value)
                else:
                    self.unplaced[element] = QPointF(*value)
            elif part == "look":
                self.styles[element] = dict(value)
                rebuilt.add(element)
            elif part == "name":
                element.name = value
                rebuilt.add(element)
            elif part == "chip":
                self.chips.pop(element, None)
                if value is not None:
                    self.chips[element] = value
            elif element in returned:
                continue
            elif part == "files":
                self.graph.restore_files(element, value)
            elif part == "locked":
                element.locked = set(value)
            elif part == "value" and port[0] in element.inputs and not element.is_wired(port[0]):
                self.graph.send(element, port[0], value)
        if (None, "ties") in target:
            ties = target[None, "ties"]
            for tie in self.ties:
                if tie not in ties:
                    self.removeItem(tie)
            for tie, (tie_links, x, y, level) in ties.items():
                tie.links, tie.level = dict(tie_links), level
                tie.setPos(x, y)
                tie.resize()
                if tie.scene() is not self:
                    self.addItem(tie)
            self.ties = list(ties)
        if (None, "notes") in target:
            notes = target[None, "notes"]
            for note in self.notes:
                if note not in notes:
                    self.removeItem(note)
            for note, (look, x, y, level) in notes.items():
                note.look, note.level = dict(look), level
                note.setPlainText(look["text"])
                note.apply_look()
                note.setPos(x, y)
                if note.scene() is not self:
                    self.addItem(note)
            self.notes = list(notes)
        if self.level is not None and self.level not in self.styles:
            self.enter(None)
        for element in rebuilt:
            if item := self.node_items.pop(element, None):
                self.unplaced[element] = item.pos()
                self.removeItem(item)
        self.front_item = None
        self.arrange(self.level)
        self.clearSelection()
        for element, item in self.node_items.items():
            item.setVisible(self.chips.get(element) is self.level)
            item.setSelected(element in returned and item.isVisible())
        self.rewire()
        self.edited.emit()

    def restack(self: Scene, node: ld.Node, stacks: dict[str, list[int]]):
        """Gives the stacks of a node the entries of a state, in order."""
        for stack, keys in stacks.items():
            for key in keys:
                if key not in node.stacks[stack]:
                    self.graph.push(node, stack, key)
            for key in [key for key in node.stacks[stack] if key not in keys]:
                self.graph.pop(node, stack, key)
            for place, key in enumerate(keys):
                self.graph.move(node, stack, key, place)
