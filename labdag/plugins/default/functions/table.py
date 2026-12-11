"""Transform tables."""

import numpy as np

import labdag as ld
from labdag.plugins.default.logic import TESTS, VALUE
from labdag.tables import CLEARED, Name, Table, TablePreview, TableSelection, TableType, offer_names
from labdag.types import NUMERIC_DTYPE_KINDS


class Transpose(TablePreview):
    """Turn each row into a column, and name the columns Row 1, Row 2, and so on.

    The cells of each new column follow source column order.
    """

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
        offer_names(self, "column", names)
        if table is None or not names:
            if self.sent:
                self.out = None
            return
        if self.column not in names:
            raise ValueError(f"Unknown column {self.column!r}.")
        self.out = table[self.column]


def is_missing(value: object) -> bool:
    """Recognize empty cells, NaN, and NaT."""
    return value is None or (
        isinstance(value, (float, complex, np.inexact, np.datetime64, np.timedelta64)) and np.isnan(value)
    )


def is_numeric(cells: np.ndarray) -> bool:
    """Recognize cells of numbers or Booleans, which numpy sorts and tests as a whole."""
    return cells.dtype.kind in NUMERIC_DTYPE_KINDS


class SortTable(TableSelection):
    """Sort whole rows by a column, or sort the cells of one row or column.

    Equal values keep their order and missing values come last. Row numbers start at 1.
    """

    KIND = "labdag.sort_table"
    descending = ld.In(ld.Bool, is_required=True)

    def find_positions(self, cells: np.ndarray) -> np.ndarray:
        if is_numeric(cells):
            absent = np.isnan(cells)
            present = np.flatnonzero(~absent)
            keys = cells[present]
            if self.descending:
                # A stable sort of the reversed keys keeps equal values in source order.
                order = (len(keys) - 1 - np.argsort(keys[::-1], kind="stable"))[::-1]
            else:
                order = np.argsort(keys, kind="stable")
            return np.concatenate((present[order], np.flatnonzero(absent)))
        present, absent = [], []
        for i, cell in enumerate(cells):
            if is_missing(cell):
                absent.append(i)
            else:
                present.append(i)
        try:
            present.sort(key=cells.__getitem__, reverse=self.descending)
        except (TypeError, ValueError) as error:
            raise ValueError(f"The selected cells must contain comparable values: {error}") from error
        return np.array(present + absent, dtype=np.intp)


class Filter(TableSelection):
    """Keep rows whose selected column passes the test, or clear cells within one row or column.

    Missing values fail the test. Row numbers start at 1.
    """

    KIND = "labdag.filter"
    test = ld.In(ld.Text, "=", choices=tuple(TESTS), is_required=True)
    value = ld.In(VALUE)

    def find_positions(self, cells: np.ndarray) -> np.ndarray:
        compare = TESTS[self.test]
        if is_numeric(cells) and isinstance(self.value, int | float):
            return np.where(np.isnan(cells) | ~compare(cells, self.value), CLEARED, np.arange(len(cells)))
        kept = (i if not is_missing(cell) and compare(cell, self.value) else CLEARED for i, cell in enumerate(cells))
        return np.fromiter(kept, dtype=np.intp, count=len(cells))
