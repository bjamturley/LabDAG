"""Read files and transform tables."""

import csv
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

import labdag as ld
from labdag.tables import Name, Table, TablePreview, TableSelection, TableType, distinct_names

from .logic import TESTS, VALUE

MENU = "table"


def sql_identifier(name):
    """Quote a SQLite table or column name."""
    if not name:
        raise ValueError("Enter a SQLite table or column name.")
    return '"' + name.replace('"', '""') + '"'


class LoadJSON(ld.Node):
    """Read the JSON value at path. Fire reload to read the file again."""

    KIND = "labdag.load_json"
    path = ld.FileInput(".json")
    reload = ld.In(ld.Trigger)
    out = ld.Out(ld.Any)

    def update(self, ports):
        if self.path:
            with open(self.path, "rb") as file:
                self.out = json.load(file)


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


class LoadCSV(TablePreview, ld.Node):
    """Read a UTF-8 CSV or TSV file as a table. Fire reload to read it again."""

    KIND = "labdag.load_csv"
    path = ld.FileInput(".csv", ".tsv")
    reload = ld.In(ld.Trigger)
    out = ld.Out(TableType)

    def update(self, ports):
        if self.path:
            delimiter = "\t" if Path(self.path).suffix.lower() == ".tsv" else ","
            with open(self.path, encoding="utf-8-sig", newline="") as file:
                reader = csv.reader(file, delimiter=delimiter, strict=True)
                columns = read_columns(next(reader, []), reader)
            self.out = Table({name: csv_column(cells) for name, cells in columns.items()})
        elif self.sent:
            self.out = None


class LoadSQLite(TablePreview, ld.Node):
    """Choose a table or view from a SQLite file. Fire reload to read it again."""

    KIND = "labdag.load_sqlite"
    path = ld.FileInput(".sqlite", ".sqlite3", ".db")
    table = Name()
    reload = ld.In(ld.Trigger)
    out = ld.Out(TableType)

    def update(self, ports):
        if not self.path:
            self.set_choices("table", ("",))
            if self.sent:
                self.out = None
            return
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            names = tuple(
                name
                for (name,) in db.execute(
                    "SELECT name FROM sqlite_schema WHERE type IN ('table', 'view') "
                    "AND name NOT GLOB 'sqlite_*' ORDER BY name COLLATE NOCASE"
                )
            )
            chosen = self.table if self.table in names else next(iter(names), None)
            self.set_choices("table", names or ("",), chosen)
            if not names:
                raise ValueError("The file has no tables or views.")
            result = db.execute(f"SELECT * FROM {sql_identifier(self.table)}")
            self.out = Table(read_columns([field[0] for field in result.description], result))


class Transpose(TablePreview, ld.Node):
    """Turn each row into a column named Row 1, Row 2, and so on, in source column order."""

    KIND = "labdag.transpose"
    table = ld.In(TableType)
    out = ld.Out(TableType)

    def update(self, ports):
        if self.table is None:
            if self.sent:
                self.out = None
            return
        columns = self.table.columns.values()
        if len({column.dtype for column in columns}) == 1:
            rows = np.stack(tuple(columns), axis=1)
        else:
            rows = (
                np.fromiter(row.values(), dtype=object, count=len(columns)) for row in self.table
            )
        self.out = Table({f"Row {i}": row for i, row in enumerate(rows, 1)}, row_count=len(columns))


class Column(ld.Node):
    """Send the cells of one table column as an array."""

    KIND = "labdag.column"
    table = ld.In(TableType)
    column = Name()
    out = ld.Out(ld.Array)

    def update(self, ports):
        names = tuple(self.table.columns) if self.table is not None else ()
        chosen = names[0] if names and self.column is None else self.column
        self.set_choices("column", names or ("",), chosen)
        if not names:
            if self.sent:
                self.out = None
            return
        if self.column not in names:
            raise ValueError(f"Unknown column {self.column!r}.")
        self.out = self.table[self.column]


def missing(value):
    """Recognize empty cells, NaN, and NaT."""
    return value is None or (
        isinstance(value, (float, complex, np.inexact, np.datetime64, np.timedelta64))
        and np.isnan(value)
    )


class Sort(TableSelection):
    """Sort whole rows by a column, or sort the cells of one row or column.

    Equal values keep their order and missing values come last. Row numbers start at 1.
    """

    KIND = "labdag.sort_table"
    descending = ld.In(ld.Bool)

    def positions(self, cells):
        present, absent = [], []
        for i, cell in enumerate(cells):
            (absent if missing(cell) else present).append(i)
        try:
            present.sort(key=cells.__getitem__, reverse=self.descending)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"The selected cells must contain comparable values: {error}"
            ) from error
        return present + absent


class Filter(TableSelection):
    """Keep rows whose selected column passes the test, or clear cells within one row or column.

    Missing values fail the test. Row numbers start at 1.
    """

    KIND = "labdag.filter"
    test = ld.In(ld.Text, "=", choices=tuple(TESTS))
    value = ld.In(VALUE)

    def positions(self, cells):
        compare = TESTS[self.test]
        return [
            i if not missing(cell) and compare(cell, self.value) else None
            for i, cell in enumerate(cells)
        ]
