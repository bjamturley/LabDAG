"""Table values, named columns, and their preview in the editor."""

import csv
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, Qt
from PyQt6.QtWidgets import QTableView

from labdag.graph import Any, DataType, In, Node, Number, Out, Stack, Text
from labdag.preview import form

DELIMITERS = {".csv": ",", ".tsv": "\t"}
SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")
TABLE_SUFFIXES = (*DELIMITERS, *SQLITE_SUFFIXES)
# The types of the cells that a column of numbers holds.
NUMBERS = (int, float, complex, np.number)


def column(values):
    """Keep one cell per row, including lists and arrays stored in individual cells."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("A table column requires a one-dimensional array.")
        return values
    values = list(values)
    filled = [v for v in values if v is not None]
    if filled and all(isinstance(v, NUMBERS) for v in filled):
        if len(filled) == len(values):
            return np.asarray(values)
        return np.asarray([np.nan if v is None else v for v in values])
    cells = np.empty(len(values), dtype=object)
    cells[:] = values
    return cells


class LogColumn:
    """Grows a column by one cell at a time. Starts with a count of empty cells.

    The column equals the one that `column` builds from the cells. A cell joins the array in
    place when the array keeps its type. Any other cell builds the array again.
    """

    def __init__(self, count):
        self.cells = [None] * count
        self.array = column(self.cells)
        # Whether every cell is empty.
        self.blank = True
        # Whether a cell holds a value that is neither a number nor empty.
        self.mixed = False

    def append(self, value):
        self.cells.append(value)
        count = len(self.cells)
        number = isinstance(value, NUMBERS)
        cell = value
        if self.mixed or (self.blank and value is None):
            fits = True
        elif (number or value is None) and self.array.dtype.kind != "O":
            cell = np.nan if value is None else value
            try:
                fits = np.result_type(self.array, np.asarray(cell)) == self.array.dtype
            except np.exceptions.DTypePromotionError:
                fits = False
        else:
            fits = False
        self.blank = self.blank and value is None
        self.mixed = self.mixed or not (number or value is None)
        if not fits:
            self.array = column(self.cells)
            return
        if count > len(self.array):
            room = np.empty(max(16, count), self.array.dtype)
            self.array = np.concatenate([self.array, room])
        self.array[count - 1] = cell

    def snapshot(self):
        """Gives the cells as an array that keeps its values while the column grows."""
        cells = self.array[: len(self.cells)]
        cells.flags.writeable = False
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


def read_columns(header, rows):
    columns = {name: [] for name in distinct_names(header)}
    for number, row in enumerate(rows, 2):
        if len(row) != len(columns):
            raise ValueError(f"Expected {len(columns)} fields in row {number}, found {len(row)}.")
        for cells, value in zip(columns.values(), row, strict=True):
            cells.append(value)
    return columns


PADDED_INTEGER = re.compile(r"^[+-]?0\d", re.MULTILINE)


def csv_column(cells):
    """Read numeric columns while preserving identifiers such as 007."""
    stripped = [cell.strip() for cell in cells]
    if not any(stripped) or PADDED_INTEGER.search("\n".join(stripped)):
        return cells
    if "" in stripped:
        stripped = [cell or np.nan for cell in stripped]
    else:
        try:
            return np.asarray(list(map(int, stripped)))
        except ValueError:
            pass
    try:
        return np.asarray(stripped, dtype=float)
    except ValueError:
        return cells


def sql_identifier(name):
    """Quote a SQLite table or column name."""
    if not name:
        raise ValueError("Enter a SQLite table or column name.")
    return '"' + name.replace('"', '""') + '"'


class Table:
    """Named NumPy columns of equal length. Index by column name, row number, or slice."""

    def __init__(self, columns, *, row_count=None, log_token=None, log_position=None):
        if not all(isinstance(name, str) for name in columns):
            raise ValueError("Table column names must be strings.")
        self.columns = {name: column(values) for name, values in columns.items()}
        lengths = {len(values) for values in self.columns.values()}
        if row_count is not None:
            lengths.add(row_count)
        if len(lengths) > 1:
            raise ValueError("Table columns must have the same length.")
        self._length = next(iter(lengths), 0)
        self.log_position = log_position
        self._log_token = log_token
        if log_token is not None:
            self._log_columns = tuple(self.columns.values())
            for values in self._log_columns:
                values.flags.writeable = False

    @property
    def log_token(self):
        """Identify snapshots from one scalar log while their original columns remain intact."""
        if self._log_token is None or len(self.columns) != len(self._log_columns):
            return None
        for current, original in zip(self.columns.values(), self._log_columns, strict=True):
            if current is not original or current.flags.writeable:
                return None
        return self._log_token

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


def read_relation(db, name):
    result = db.execute(f"SELECT * FROM {sql_identifier(name)}")
    return Table(read_columns([field[0] for field in result.description], result))


def read_table_file(path, *, read_sqlite=None):
    """Read a table. A SQLite reader can choose a relation from the open database."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in DELIMITERS:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file, delimiter=DELIMITERS[suffix], strict=True)
            columns = read_columns(next(reader, []), reader)
        return Table({name: csv_column(cells) for name, cells in columns.items()})
    if suffix not in SQLITE_SUFFIXES:
        raise ValueError("Choose a CSV, TSV, or SQLite file.")
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        names = tuple(
            name
            for (name,) in db.execute(
                "SELECT name FROM sqlite_schema WHERE type IN ('table', 'view') "
                "AND name NOT GLOB 'sqlite_*' ORDER BY name COLLATE NOCASE"
            )
        )
        if not names:
            raise ValueError("The file has no tables or views.")
        return read_sqlite(db, names) if read_sqlite else read_relation(db, names[0])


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


def table_view():
    """Builds a view of a table, and returns it with the function that shows a table in it."""
    view = QTableView()
    view.setModel(Cells(view))
    view.setAlternatingRowColors(True)
    view.horizontalHeader().setStretchLastSection(True)
    return view, view.model().show


TableType = Table.wire_type = DataType(
    "Table",
    color="#4db6ac",
    load_file=read_table_file,
    file_filter=f"Table files ({' '.join('*' + ext for ext in TABLE_SUFFIXES)});;All files (*)",
    preview=table_view,
)


class TablePreview:
    """Show the table from a node's out port."""

    def figure(self):
        return table_view()[0]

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

    def hidden_ports(self):
        return {"column"} if self.scope == "Row" else {"row"}

    def positions(self, cells):
        """Return a permutation for a sort, or replace rejected indexes with None for a filter."""
        raise NotImplementedError

    def update(self, ports):
        table = self.table
        names = tuple(table.columns) if table is not None else ()
        chosen = names[0] if names and self.column is None else self.column
        self.set_choices("column", names or ("",), chosen)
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
