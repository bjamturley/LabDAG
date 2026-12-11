"""Table values, named columns, and their preview in the editor."""

from __future__ import annotations

import csv
import pathlib
import re
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from typing import TYPE_CHECKING, ClassVar, SupportsIndex, overload

import numpy as np

import labdag as ld
from labdag.ports import EMPTY_CHOICES

if TYPE_CHECKING:
    from labdag.ui.table_view import TableView

# The field delimiter of each delimited table suffix.
DELIMITERS = {".csv": ",", ".tsv": "\t"}
SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")
TABLE_SUFFIXES = (*DELIMITERS, *SQLITE_SUFFIXES)
# The types of the cells that a column of numbers holds.
NUMBERS = (int, float, complex, np.number)
# A table column holds one cell per row along one axis.
COLUMN_DIMENSIONS = 1
# Table files hold the column names in row 1 and the rows of cells below it.
HEADER_ROW = 1
# The fewest empty cells that a log column adds when its array fills. Larger logs double the array.
LOG_GROWTH_CELLS = 16
# NumPy dtype kinds that store None as a missing value: float and complex NaN, datetime and timedelta NaT.
MISSING_KINDS = "fcMm"


def build_column(values: Iterable[object]) -> np.ndarray:
    """Returns an array with one cell per row. A cell can hold a list or an array."""
    if isinstance(values, np.ndarray):
        if values.ndim != COLUMN_DIMENSIONS:
            raise ValueError("A table column requires a one-dimensional array.")
        return values
    values = list(values)
    filled = [value for value in values if value is not None]
    if filled and all(isinstance(value, NUMBERS) for value in filled):
        if len(filled) == len(values):
            return np.asarray(values)
        return np.asarray([np.nan if value is None else value for value in values])
    cells = np.empty(len(values), dtype=object)
    cells[:] = values
    return cells


class LogColumn:
    """Grows a column by one cell at a time. Starts with a count of empty cells.

    The column equals the one that `build_column` builds from the cells. A cell joins the array
    in place when the array keeps its type. Any other cell rebuilds the array.
    """

    def __init__(self, count: int):
        self.cells = [None] * count
        self.array = build_column(self.cells)
        # Whether every cell is empty.
        self.is_blank = True
        # Whether a cell holds a value other than a number or None.
        self.is_mixed = False

    def append(self, value: object):
        self.cells.append(value)
        count = len(self.cells)
        is_number = isinstance(value, NUMBERS)
        cell = value
        if self.is_mixed or (self.is_blank and value is None):
            can_fit = True
        elif (is_number or value is None) and self.array.dtype.kind != "O":
            cell = np.nan if value is None else value
            try:
                can_fit = np.result_type(self.array, np.asarray(cell)) == self.array.dtype
            except np.exceptions.DTypePromotionError:
                can_fit = False
        else:
            can_fit = False
        self.is_blank = self.is_blank and value is None
        self.is_mixed = self.is_mixed or not (is_number or value is None)
        if not can_fit:
            self.array = build_column(self.cells)
            return
        if count > len(self.array):
            room = np.empty(max(LOG_GROWTH_CELLS, count), self.array.dtype)
            self.array = np.concatenate([self.array, room])
        self.array[count - 1] = cell

    def take_snapshot(self) -> np.ndarray:
        """Returns the cells as a read-only array that keeps its values while the column grows."""
        cells = self.array[: len(self.cells)]
        cells.flags.writeable = False
        return cells


def deduplicate_names(names: Sequence[str]) -> Iterator[str]:
    """Yields each name, and numbers a duplicate with the first suffix that no other column takes."""
    reserved = set(names)
    counts = {}
    for name in names:
        if name not in counts:
            counts[name] = 1
            yield name
            continue
        candidate = name
        while candidate in reserved:
            counts[name] += 1
            candidate = f"{name} {counts[name]}"
        reserved.add(candidate)
        yield candidate


def read_columns(header: Sequence[str], rows: Iterable[Sequence]) -> dict[str, list]:
    columns: dict[str, list] = {name: [] for name in deduplicate_names(header)}
    for number, row in enumerate(rows, HEADER_ROW + 1):
        if len(row) != len(columns):
            raise ValueError(f"Expected {len(columns)} fields in row {number}, found {len(row)}.")
        for cells, value in zip(columns.values(), row, strict=True):
            cells.append(value)
    return columns


# Matches a zero-padded integer such as 007, which keeps its CSV column as text.
PADDED_INTEGER = re.compile(r"^[+-]?0\d", re.MULTILINE)


def parse_csv_column(cells: list[str]) -> list[str] | np.ndarray:
    """Returns an array for a column of numbers, else the cells as text.

    A zero-padded integer such as 007 keeps the column as text.
    """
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


def quote_sql_identifier(name: str) -> str:
    """Quotes a SQLite table or column name."""
    if not name:
        raise ValueError("Enter a SQLite table or column name.")
    return '"' + name.replace('"', '""') + '"'


class Table:
    """Named NumPy columns of equal length. Index by column name, row number, or slice."""

    wire_type: ClassVar[ld.DataType[Table]]

    def __init__(
        self,
        columns: Mapping[str, Iterable[object]],
        *,
        row_count: int | None = None,
        log_token: object | None = None,
        log_position: tuple | None = None,
    ):
        if not all(isinstance(name, str) for name in columns):
            raise ValueError("Table column names must be strings.")
        self.columns = {name: build_column(values) for name, values in columns.items()}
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
    def log_token(self) -> object | None:
        """Returns the token of the log that built the snapshot, or None.

        The token stays while the snapshot holds the read-only columns of the log.
        """
        if self._log_token is None or len(self.columns) != len(self._log_columns):
            return None
        for current, original in zip(self.columns.values(), self._log_columns, strict=True):
            if current is not original or current.flags.writeable:
                return None
        return self._log_token

    @classmethod
    def from_records(cls, records: Iterable[object]) -> Table:
        records = list(records)
        rows = [record for record in records if isinstance(record, dict)]
        if len(rows) < len(records):
            raise ValueError("Expected a list of records.")
        names = dict.fromkeys(name for row in rows for name in row)
        return cls({name: [row.get(name) for row in rows] for name in names}, row_count=len(rows))

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[dict[str, object]]:
        return (self[index] for index in range(len(self)))

    @overload
    def __getitem__(self, key: str) -> np.ndarray: ...

    @overload
    def __getitem__(self, key: SupportsIndex) -> dict[str, object]: ...

    @overload
    def __getitem__(self, key: slice) -> Table: ...

    def __getitem__(self, key: str | SupportsIndex | slice) -> np.ndarray | Table | dict[str, object]:
        if isinstance(key, str):
            return self.columns[key]
        if isinstance(key, slice):
            return Table(
                {name: values[key] for name, values in self.columns.items()},
                row_count=len(range(len(self))[key]),
            )
        index = range(len(self))[key]
        return {name: values[index] for name, values in self.columns.items()}

    def __str__(self) -> str:
        return f"{len(self)} rows, {len(self.columns)} columns"


def read_relation(db: sqlite3.Connection, name: str) -> Table:
    cursor = db.execute(f"SELECT * FROM {quote_sql_identifier(name)}")  # noqa: S608 - quote_sql_identifier quotes the relation name.
    return Table(read_columns([field[0] for field in cursor.description], cursor))


@overload
def read_table_file(path: str) -> Table: ...


@overload
def read_table_file(
    path: str, *, read_sqlite: Callable[[sqlite3.Connection, tuple[str, ...]], Table | None]
) -> Table | None: ...


def read_table_file(
    path: str, *, read_sqlite: Callable[[sqlite3.Connection, tuple[str, ...]], Table | None] | None = None
) -> Table | None:
    """Reads a CSV, TSV, or SQLite table. A SQLite reader chooses a relation from the open database."""
    source = pathlib.Path(path)
    suffix = source.suffix.lower()
    if suffix in DELIMITERS:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter=DELIMITERS[suffix], strict=True)
            columns = read_columns(next(reader, []), reader)
        return Table({name: parse_csv_column(cells) for name, cells in columns.items()})
    if suffix not in SQLITE_SUFFIXES:
        raise ValueError("Choose a CSV, TSV, or SQLite file.")
    uri = source.resolve().as_uri() + "?mode=ro"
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


def make_table_preview() -> tuple[TableView, Callable[[Table | None], None]]:
    """Builds a view of a table, and returns it with the function that shows a table in it."""
    from labdag.ui.table_view import TableView  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

    view = TableView()
    return view, view.display


TableType = Table.wire_type = ld.register_type(
    ld.DataType(
        "Table",
        color="#4db6ac",
        load_file=read_table_file,
        file_filter=f"Table files ({' '.join('*' + suffix for suffix in TABLE_SUFFIXES)});;All files (*)",
    )
)


class TablePreview(ld.Node["TableView"]):
    """Show the table from a node's out port."""

    out: ld.Out[Table]

    def make_figure(self) -> TableView:
        return make_table_preview()[0]

    def draw(self, figure: TableView):
        figure.display(self.out)


class Name(ld.In[str | None]):
    """Accept a saved or wired name before the source supplies its choices."""

    def __init__(self):
        super().__init__(ld.Text, None, choices=EMPTY_CHOICES, should_sort_choices=False)

    def check(self, value: object):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{self.name} expects a name.")
        if self.choices != EMPTY_CHOICES and value is not None:
            super().check(value)


def offer_names(node: ld.Node, port: str, names: tuple[str, ...]):
    """Offers names on a Name input, and chooses the first name while the input holds none."""
    value = node.values[port]
    node.set_choices(port, names or EMPTY_CHOICES, names[0] if names and value is None else value)


def replace_cells(
    values: np.ndarray, index: int | np.ndarray, value: object, source_dtype: np.dtype | None = None
) -> np.ndarray:
    """Copy a column and preserve cell values when an edit requires a different type."""
    if values.dtype == source_dtype or (value is None and values.dtype.kind in MISSING_KINDS):
        cells = values.copy()
    else:
        cells = np.fromiter(values, dtype=object, count=len(values))
    cells[index] = value
    return cells


# The position of a cell that a filter rejects.
CLEARED = -1


class TableSelection(TablePreview):
    """Apply a selection to whole rows or to the cells of one row or column."""

    table = ld.In(TableType)
    scope = ld.In(ld.Text, "Table", choices=("Table", "Row", "Column"), should_sort_choices=False)
    column = Name()
    row = ld.In(ld.Number, 1)
    out = ld.Out(TableType)

    def find_hidden_ports(self) -> set[str]:
        return {"column"} if self.scope == "Row" else {"row"}

    def find_positions(self, cells: np.ndarray) -> np.ndarray:
        """Return a permutation for a sort, or mark rejected indexes with CLEARED for a filter."""
        raise NotImplementedError

    def update(self, _ports: set[str]):
        table = self.table
        names = tuple(table.columns) if table is not None else ()
        offer_names(self, "column", names)
        if table is None or not names or not len(table):
            if table is not None or self.sent:
                self.out = table
            return
        if self.scope == "Row":
            number = self.row
            if number is None or not 1 <= number <= len(table) or number != int(number):
                raise ValueError(f"Choose a whole row number from 1 to {len(table)}.")
            row = int(number) - 1
            cells = np.fromiter(table[row].values(), dtype=object, count=len(names))
            columns = table.columns.copy()
            for target, source in enumerate(self.find_positions(cells)):
                if target == source:
                    continue
                name = names[target]
                if source == CLEARED:
                    columns[name] = replace_cells(columns[name], row, None)
                else:
                    columns[name] = replace_cells(columns[name], row, cells[source], table[names[source]].dtype)
            self.out = Table(columns)
            return
        if self.column not in table.columns:
            raise ValueError(f"Unknown column {self.column!r}.")
        cells = table[self.column]
        positions = self.find_positions(cells)
        if self.scope == "Table":
            rows = positions[positions != CLEARED]
            self.out = Table({name: values[rows] for name, values in table.columns.items()})
            return
        cleared = positions == CLEARED
        selected = replace_cells(cells, cleared, None) if cleared.any() else cells[positions]
        self.out = Table(table.columns | {self.column: selected})
