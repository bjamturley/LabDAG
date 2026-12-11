"""Transform tables."""

import numpy as np

import labdag as ld
from labdag.plugins.default.logic import TESTS, VALUE
from labdag.tables import Name, Table, TablePreview, TableSelection, TableType


class Transpose(TablePreview):
    """Turn each row into a column named Row 1, Row 2, and so on, in source column order."""

    KIND = "labdag.transpose"
    table = ld.In(TableType)
    out = ld.Out(TableType)

    def update(self, _ports: set[str]):
        if self.table is None:
            if self.sent:
                self.out = None
            return
        columns = self.table.columns.values()
        if len({column.dtype for column in columns}) == 1:
            rows = np.stack(tuple(columns), axis=1)
        else:
            rows = (np.fromiter(row.values(), dtype=object, count=len(columns)) for row in self.table)
        self.out = Table({f"Row {i}": row for i, row in enumerate(rows, 1)}, row_count=len(columns))


class Column(ld.Node):
    """Send the cells of one table column as an array."""

    KIND = "labdag.column"
    table = ld.In(TableType)
    column = Name()
    out = ld.Out(ld.Array)

    def update(self, _ports: set[str]):
        table = self.table
        names = tuple(table.columns) if table is not None else ()
        chosen = names[0] if names and self.column is None else self.column
        self.set_choices("column", names or ("",), chosen)
        if table is None or not names:
            if self.sent:
                self.out = None
            return
        if self.column not in names:
            raise ValueError(f"Unknown column {self.column!r}.")
        self.out = table[self.column]


def missing(value: object) -> bool:
    """Recognize empty cells, NaN, and NaT."""
    return value is None or (
        isinstance(value, (float, complex, np.inexact, np.datetime64, np.timedelta64)) and np.isnan(value)
    )


def numeric(cells: np.ndarray) -> bool:
    """Recognize cells of numbers or Booleans, which numpy sorts and tests as a whole."""
    return cells.dtype.kind in "biuf"


class Sort(TableSelection):
    """Sort whole rows by a column, or sort the cells of one row or column.

    Equal values keep their order and missing values come last. Row numbers start at 1.
    """

    KIND = "labdag.sort_table"
    descending = ld.In(ld.Bool, is_required=True)

    def positions(self, cells: np.ndarray) -> list[int]:
        if numeric(cells):
            absent = np.isnan(cells)
            present = np.flatnonzero(~absent)
            keys = cells[present]
            if self.descending:
                # A stable sort of the reversed keys keeps equal values in source order.
                order = (len(keys) - 1 - np.argsort(keys[::-1], kind="stable"))[::-1]
            else:
                order = np.argsort(keys, kind="stable")
            return [*present[order].tolist(), *np.flatnonzero(absent).tolist()]
        present, absent = [], []
        for i, cell in enumerate(cells):
            (absent if missing(cell) else present).append(i)
        try:
            present.sort(key=cells.__getitem__, reverse=self.descending)
        except (TypeError, ValueError) as error:
            raise ValueError(f"The selected cells must contain comparable values: {error}") from error
        return present + absent


class Filter(TableSelection):
    """Keep rows whose selected column passes the test, or clear cells within one row or column.

    Missing values fail the test. Row numbers start at 1.
    """

    KIND = "labdag.filter"
    test = ld.In(ld.Text, "=", choices=tuple(TESTS), is_required=True)
    value = ld.In(VALUE)

    def positions(self, cells: np.ndarray) -> list[int | None]:
        compare = TESTS[self.test]
        if numeric(cells) and isinstance(self.value, int | float):
            indexes = np.arange(len(cells)).astype(object)
            indexes[np.isnan(cells) | ~compare(cells, self.value)] = None
            return indexes.tolist()
        return [i if not missing(cell) and compare(cell, self.value) else None for i, cell in enumerate(cells)]
