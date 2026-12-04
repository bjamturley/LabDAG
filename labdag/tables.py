"""Table values, named columns, and their preview in the editor."""

import copy

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, Qt
from PyQt6.QtWidgets import QTableView

from labdag.graph import Any, DataType, In, Node, Number, Out, Stack, Text
from labdag.preview import form


def column(values):
    """Keep one cell per row, including lists and arrays stored in individual cells."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("A table column requires a one-dimensional array.")
        return values
    values = list(values)
    filled = [v for v in values if v is not None]
    if filled and all(isinstance(v, (int, float, complex, np.number)) for v in filled):
        if len(filled) == len(values):
            return np.asarray(values)
        return np.asarray([np.nan if v is None else v for v in values])
    cells = np.empty(len(values), dtype=object)
    cells[:] = values
    return cells


def labeled_columns():
    return Stack(value=In(Any), label=In(Text, beside="value"))


def column_labels(columns):
    """Use the label or the wire type name for each column."""
    return [
        column.label or column.node.graph.resolve(column.node, f"{column.prefix}.value").name
        for column in columns
    ]


def distinct_names(names):
    """Number duplicate headings without taking another column's name."""
    reserved = set(names)
    counts = {}
    for name in names:
        if name not in counts:
            counts[name] = 1
            yield name
        else:
            while True:
                counts[name] += 1
                candidate = f"{name} {counts[name]}"
                if candidate not in reserved:
                    reserved.add(candidate)
                    yield candidate
                    break


class Table:
    """Named NumPy columns of equal length. Index by column name, row number, or slice."""

    def __init__(self, columns, *, row_count=None):
        if not all(isinstance(name, str) for name in columns):
            raise ValueError("Table column names must be strings.")
        self.columns = {name: column(values) for name, values in columns.items()}
        lengths = {len(values) for values in self.columns.values()}
        if row_count is not None:
            lengths.add(row_count)
        if len(lengths) > 1:
            raise ValueError("Table columns must have the same length.")
        self._length = next(iter(lengths), 0)

    @classmethod
    def from_records(cls, records):
        records = list(records)
        if not all(isinstance(record, dict) for record in records):
            raise ValueError("Expected a list of records.")
        names = dict.fromkeys(name for record in records for name in record)
        return cls({name: [r.get(name) for r in records] for name in names}, row_count=len(records))

    def __len__(self):
        return self._length

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.columns[key]
        rows = range(len(self))[key]
        if isinstance(key, slice):
            return Table(
                {name: col[key] for name, col in self.columns.items()}, row_count=len(rows)
            )
        return {name: col[rows] for name, col in self.columns.items()}

    def __str__(self):
        return f"{len(self)} rows, {len(self.columns)} columns"


TableType = Table.wire_type = DataType("Table", color="#4db6ac")


class Cells(QAbstractTableModel):
    """Read the cells that the view requests from the latest table."""

    table = None
    names = ()

    def show(self, table):
        self.beginResetModel()
        self.table = table
        self.names = tuple(table.columns) if table is not None else ()
        self.endResetModel()

    def rowCount(self, parent=None):
        if self.table is None or (parent is not None and parent.isValid()):
            return 0
        return len(self.table)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.names)

    def data(self, index, role):
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            return form(self.table[self.names[index.column()]][index.row()])
        return None

    def headerData(self, section, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole:
            if orientation == Qt.Orientation.Horizontal:
                return self.names[section]
            return section + 1
        return None


class TablePreview:
    """Show the table from a node's out port."""

    def figure(self):
        view = QTableView()
        view.setModel(Cells(view))
        view.setAlternatingRowColors(True)
        view.horizontalHeader().setStretchLastSection(True)
        return view

    def draw(self, figure):
        figure.model().show(self.sent.get("out"))


class Name(In):
    """Accept a saved or wired name before the source supplies its choices."""

    def __init__(self):
        super().__init__(Text, None, choices=("",), sort_choices=False)

    def check(self, value):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{self.name} expects a name.")
        if self.choices != ("",) and value is not None:
            super().check(value)


def replace_cells(values, index, value, source_dtype=None):
    """Copy a column and preserve cell values when an edit requires a different type."""
    if values.dtype == source_dtype or (value is None and values.dtype.kind in "fcMm"):
        result = values.copy()
    else:
        result = np.fromiter(values, dtype=object, count=len(values))
    result[index] = value
    return result


class TableSelection(TablePreview, Node):
    """Apply a selection to whole rows or to the cells of one row or column."""

    table = In(TableType)
    scope = In(Text, "Table", choices=("Table", "Row", "Column"), sort_choices=False)
    column = Name()
    row = In(Number, 1)
    out = Out(TableType)

    def __init__(self, graph):
        super().__init__(graph)
        self.inputs["column"] = copy.copy(type(self).column)

    def hidden_ports(self):
        return {"column"} if self.scope == "Row" else {"row"}

    def positions(self, cells):
        """Return a permutation for a sort, or replace rejected indices with None for a filter."""
        raise NotImplementedError

    def update(self, ports):
        table = self.table
        names = tuple(table.columns) if table is not None else ()
        port = self.inputs["column"]
        choices = names or ("",)
        if port.choices != choices or (names and self.column is None):
            port.choices = choices
            if names and self.column is None:
                self.values["column"] = names[0]
            self.graph.changed(self, "column")
        if table is None or not names or not len(table):
            if table is not None or self.sent:
                self.out = table
            return
        if self.scope == "Row":
            if not 1 <= self.row <= len(table) or self.row != int(self.row):
                raise ValueError(f"Choose a whole row number from 1 to {len(table)}.")
            row = int(self.row) - 1
            cells = tuple(table[row].values())
            columns = table.columns.copy()
            for target, source in enumerate(self.positions(cells)):
                if target == source:
                    continue
                name = names[target]
                if source is None:
                    columns[name] = replace_cells(columns[name], row, None)
                else:
                    columns[name] = replace_cells(
                        columns[name], row, cells[source], table[names[source]].dtype
                    )
            self.out = Table(columns)
            return
        if self.column not in table.columns:
            raise ValueError(f"Unknown column {self.column!r}.")
        cells = table[self.column]
        positions = self.positions(cells)
        if self.scope == "Table":
            rows = [i for i in positions if i is not None]
            self.out = Table({name: col[rows] for name, col in table.columns.items()})
            return
        if None in positions:
            selected = replace_cells(cells, [i is None for i in positions], None)
        else:
            selected = cells[positions]
        self.out = Table(table.columns | {self.column: selected})
