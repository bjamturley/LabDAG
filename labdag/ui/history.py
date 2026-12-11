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


def diff_states(before: dict, after: dict) -> dict:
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
    def capture_state(self: Scene) -> dict:
        """Describes each part of the canvas that an edit changes.

        The parts are the style, the place, and the chip of each node and of each chip, the
        stacks, the files, the locks, and the own value of each unwired input of each node,
        the wires, the ties, and the notes.
        """
        ties = {tie: (dict(tie.wires), tie.x(), tie.y(), tie.level) for tie in self.ties}
        notes = {note: (dict(note.style), note.x(), note.y(), note.level) for note in self.notes}
        state = {
            (None, "wires"): tuple(self.graph.wires),
            (None, "ties"): ties,
            (None, "notes"): notes,
        }
        for element, style in self.styles.items():
            position = self.find_position(element)
            state[element, "style"] = dict(style)
            state[element, "place"] = position.x(), position.y()
            state[element, "chip"] = self.chips.get(element)
            if isinstance(element, Chip):
                state[element, "name"] = element.name
                continue
            state[element, "stacks"] = {name: tuple(keys) for name, keys in element.stacks.items()}
            state[element, "files"] = dict(element.files)
            state[element, "locked"] = frozenset(element.locked)
            for port, value in element.values.items():
                if port not in element.files and not self.graph.find_sources(element, port):
                    state[element, "value", port] = value
        return state

    def begin(self: Scene) -> bool:
        """Starts an edit that `commit` ends. Returns False inside another edit, which it joins."""
        if self.edit_start_state is not None:
            return False
        self.edit_start_state = self.capture_state()
        return True

    def commit(self: Scene):
        """Ends an edit and keeps what it changed, for `undo`."""
        self.prune_ties()
        before, self.edit_start_state = self.edit_start_state, None
        if before is None:
            return
        self.record(diff_states(before, self.capture_state()))

    @contextmanager
    def edit(self: Scene) -> Generator[None]:
        """Keeps what the edit inside changes, for `undo`."""
        is_outermost = self.begin()
        try:
            yield
        finally:
            if is_outermost:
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

        A node or a chip that this side lacks leaves the canvas. One that it has returns to the
        canvas, and the canvas selects it. The wires stay as they are, with a message, if those of
        this side close a loop or join ports whose types disagree by now.
        """
        target = {key: values[side] for key, values in changes.items()}
        target_styles = {key[0]: style for key, style in target.items() if key[1] == "style"}
        self.discard([element for element, style in target_styles.items() if style is ABSENT])
        returned = [
            element for element, style in target_styles.items() if style is not ABSENT and element not in self.styles
        ]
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
        if (None, "wires") in target:
            wires, others = list(target[None, "wires"]), changes[None, "wires"][1 - side]
            if tuple(self.graph.wires) != others:
                # The wires changed after the edit. The current wires stay, except those that the
                # other side has and this side lacks, and the wires of this side return.
                wires = [wire for wire in self.graph.wires if wire in wires or wire not in others]
                wires += [wire for wire in target[None, "wires"] if wire not in wires]
            try:
                self.graph.adopt(wires)
            except ValueError as error:
                self.failed.emit(str(error))
        for (element, part, *port), value in kept.items():
            if part == "place":
                if element in self.node_items:
                    self.node_items[element].setPos(*value)
                else:
                    self.unplaced[element] = QPointF(*value)
            elif part == "style":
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
            for tie, (tie_wires, x, y, level) in ties.items():
                tie.wires, tie.level = dict(tie_wires), level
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
            for note, (style, x, y, level) in notes.items():
                note.style, note.level = dict(style), level
                note.setPlainText(style["text"])
                note.apply_style()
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
        self.sync_canvas()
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
