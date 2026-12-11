"""Incremental export of table snapshots."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pathlib
import pickle
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from datetime import date, time
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from labdag.files import replacement
from labdag.geometry import Point
from labdag.signals import Signal
from labdag.tables import HEADER_ROW, Table, quote_sql_identifier
from labdag.types import NUMERIC_DTYPE_KINDS

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet

# Excel caps a worksheet at 16,384 columns, from A to XFD.
XLSX_COLUMNS = 16384
# Excel caps a worksheet at 1,048,576 rows.
XLSX_ROWS = 1048576
# Excel caps the text of a cell at 32,767 characters.
XLSX_CELL_LENGTH = 32767
# openpyxl writes numbers with 16 significant digits.
XLSX_DIGITS = 16
# NumPy dtype kinds whose tolist() returns the exported cells: numbers, complex numbers, text, and bytes.
NATIVE_KINDS = NUMERIC_DTYPE_KINDS + "cUS"


class FileStamp(NamedTuple):
    """Identifies a file by device and inode, and its version by size and modification time."""

    identity: tuple[int, int]
    size: int
    modified_ns: int


def read_stamp(path: pathlib.Path) -> FileStamp:
    status = path.stat()
    return FileStamp((status.st_dev, status.st_ino), status.st_size, status.st_mtime_ns)


def export_cell(value: object) -> object:
    """Returns the value that a file stores for a cell. Lists, records, and arrays become JSON text."""
    if isinstance(value, Point):
        return str(value)
    if isinstance(value, Signal):
        value = value.samples
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, list | dict):
        return json.dumps(value)
    if isinstance(value, date | time):
        return value.isoformat()
    return value


def export_rows(table: Table, start: int = 0) -> Iterator[tuple[object, ...]]:
    """Returns the exported cells of each row from `start`. A column of a native kind converts in one call."""
    if not table.columns:
        return (() for _ in range(start, len(table)))
    columns = (
        values[start:].tolist() if values.dtype.kind in NATIVE_KINDS else map(export_cell, values[start:])
        for values in table.columns.values()
    )
    return zip(*columns, strict=True)


def format_csv_cell(value: object) -> str:
    """Returns the text of a cell in a CSV file. None and NaN leave the cell empty."""
    is_blank = value is None or (isinstance(value, float) and math.isnan(value))
    return "" if is_blank else str(value)


def export_csv_rows(table: Table, start: int = 0) -> Iterator[tuple[str, ...]]:
    return (tuple(map(format_csv_cell, row)) for row in export_rows(table, start))


def is_same_csv_cell(value: object, stored: str) -> bool:
    """Compare numeric fields by value and preserve the spelling of text fields."""
    if format_csv_cell(value) == stored:
        return True
    if not (type(value) is int or type(value) is float or type(value) is complex) or value.imag:
        return False
    text = format_csv_cell(value.real)
    if not text or not stored:
        return text == stored
    try:
        return Decimal(text) == Decimal(stored)
    except InvalidOperation:
        return False


def hash_columns(table: Table, count: int, file_format: str) -> tuple[bytes, ...]:
    """Returns a SHA-256 digest of the first `count` cells of each column.

    A native column hashes its bytes in bulk. An object column hashes its exported cells.
    """
    digests = []
    for values in table.columns.values():
        prefix = values[:count]
        if values.dtype.hasobject:
            cells = map(export_cell, prefix)
            if file_format == "CSV":
                cells = map(format_csv_cell, cells)
            column_bytes = pickle.dumps(tuple(cells))
        else:
            column_bytes = np.ascontiguousarray(prefix).view(np.uint8)
        digests.append(hashlib.sha256(column_bytes).digest())
    return tuple(digests)


def check_prefix(
    table: Table, header: Iterable[str | None], saved: Iterator[Sequence], file_format: str, archived: int
) -> int:
    """Returns the count of saved rows after the archived ones.

    Raises ValueError unless the saved columns and rows match the start of the table.
    """
    if file_format == "XLSX":
        header = ("" if name is None else name for name in header)
    if tuple(table.columns) != tuple(header):
        raise ValueError("The saved columns differ. Turn on overwrite to replace the table.")
    for _ in range(archived):
        if next(saved, None) is None:
            raise ValueError("The file lacks rows from a previous batch.")
    count = 0
    incoming = export_rows(table)
    for count, stored in enumerate(saved, 1):
        row = next(incoming, None)
        if row is None:
            raise ValueError(f"Row {archived + count} is missing. Turn on overwrite to replace the table.")
        if file_format == "CSV":
            is_match = len(row) == len(stored) and all(map(is_same_csv_cell, row, stored))
        elif file_format == "XLSX":
            is_match = tuple(map(normalize_excel_value, row)) == tuple(map(normalize_excel_value, stored))
        else:
            row = tuple(None if isinstance(value, float) and math.isnan(value) else value for value in row)
            is_match = row == tuple(stored)
        if not is_match:
            raise ValueError(f"Row {archived + count} differs. Turn on overwrite to replace the table.")
    return count


def normalize_excel_value(value: object) -> object:
    """Returns the value that an XLSX cell holds after a save and a load.

    A number keeps XLSX_DIGITS significant digits. Non-finite numbers and empty text become None.
    """
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return float(format(value, f".{XLSX_DIGITS}g")) if math.isfinite(value) else None
    return None if value == "" else value


class TableExport:
    """Keep progress for the active destination. Recheck the file after external changes."""

    def __init__(self):
        self.destination: tuple[pathlib.Path, str] | None = None
        # The log position of the last saved table.
        self.position: tuple | None = None
        # The count of rows that earlier batches saved before the source table cleared them.
        self.archived = 0
        # The stamp of the file after the last save, or None when the file needs a check.
        self.stamp: FileStamp | None = None
        self.db: sqlite3.Connection | None = None
        # The SQLite data version after the last save.
        self.version: int | None = None
        self.book: Workbook | None = None
        # The count of rows from the current batch in the file.
        self.count = 0
        self.schema: tuple[tuple[str, np.dtype], ...] = ()
        self.log_token: object | None = None
        self.digests: tuple[bytes, ...] | None = None

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        self.book = None
        self.stamp = None

    def save(self, table: Table, path: str | pathlib.Path, file_format: str, *, should_overwrite: bool):
        path = pathlib.Path(path).absolute()
        if self.destination != (path, file_format):
            self.close()
            self.destination = path, file_format
            self.position = None
            self.archived = 0
        try:
            stamp = read_stamp(path)
        except FileNotFoundError:
            stamp = None
        if not should_overwrite and stamp is None and not len(table):
            return
        if (
            file_format == "SQLite"
            and self.db is not None
            and (stamp is None or self.stamp is None or stamp.identity != self.stamp.identity)
        ):
            self.close()
        is_known = stamp is not None and stamp == self.stamp
        schema = tuple((name, values.dtype) for name, values in table.columns.items())

        archived = 0
        position = table.log_position
        if not should_overwrite and stamp and position and self.position and position[0] is self.position[0]:
            cleared = position[1] - self.position[1]
            if cleared not in (0, self.count):
                raise ValueError("Table cleared rows before Save Table could save them.")
            archived = self.archived + cleared

        try:
            if file_format == "SQLite":
                if self.db is None:
                    # The thread that closes the database differs from the thread that saves.
                    self.db = sqlite3.connect(path, check_same_thread=False)
                with self.db as db:
                    db.execute("BEGIN IMMEDIATE")
                    version = db.execute("PRAGMA data_version").fetchone()[0]
                    is_known = is_known and version == self.version
                    start = self.find_start_row(
                        table,
                        schema,
                        file_format,
                        is_known=is_known,
                        should_overwrite=should_overwrite,
                        archived=archived,
                    )
                    self.write_sqlite(db, table, start, should_overwrite=should_overwrite, archived=archived)
                    self.version = version
            else:
                start = self.find_start_row(
                    table, schema, file_format, is_known=is_known, should_overwrite=should_overwrite, archived=archived
                )
                if file_format == "CSV":
                    self.write_csv(table, path, start, should_overwrite=should_overwrite, archived=archived)
                else:
                    self.write_excel(
                        table,
                        path,
                        start,
                        should_overwrite=should_overwrite,
                        is_known=is_known,
                        stamp=stamp,
                        archived=archived,
                    )
            if not should_overwrite and is_known and position == self.position and start == self.count == len(table):
                return
            self.position = position
            self.archived = archived
            self.count = len(table)
            self.schema = schema
            self.log_token = table.log_token
            self.digests = hash_columns(table, self.count, file_format) if self.log_token is None else None
            self.stamp = read_stamp(path)
        except Exception:
            self.stamp = None
            self.book = None
            raise

    def find_start_row(
        self,
        table: Table,
        schema: tuple[tuple[str, np.dtype], ...],
        file_format: str,
        *,
        is_known: bool,
        should_overwrite: bool,
        archived: int,
    ) -> int | None:
        """Returns the first row of the table that the file lacks, or None when the saved rows need a check."""
        if should_overwrite:
            return 0
        if is_known and (archived != self.archived or not self.count):
            has_same_columns = tuple(table.columns) == tuple(name for name, _ in self.schema)
            if has_same_columns and archived >= self.archived:
                return 0
            return None
        if is_known and schema == self.schema and len(table) >= self.count:
            if table.log_token is not None and table.log_token is self.log_token:
                return self.count
            if self.digests is not None and hash_columns(table, self.count, file_format) == self.digests:
                return self.count
        return None

    def write_sqlite(
        self, db: sqlite3.Connection, table: Table, start: int | None, *, should_overwrite: bool, archived: int
    ):
        if not table.columns:
            raise ValueError("SQLite requires at least one column.")
        if start is None:
            has_data_table = (
                db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'data' COLLATE NOCASE").fetchone() is not None
            )
            if archived and not has_data_table:
                raise ValueError("The data table lacks rows from a previous batch.")
            if has_data_table:
                with closing(db.execute("SELECT * FROM data")) as saved:
                    names = (field[0] for field in saved.description)
                    start = check_prefix(table, names, saved, "SQLite", archived)
        if should_overwrite:
            db.execute("DROP TABLE IF EXISTS data")
        if should_overwrite or start is None:
            fields = ", ".join(map(quote_sql_identifier, table.columns))
            db.execute(f"CREATE TABLE data ({fields})")
            start = 0
        if start < len(table):
            params = ", ".join("?" for _ in table.columns)
            db.executemany(f"INSERT INTO data VALUES ({params})", export_rows(table, start))  # noqa: S608 - params contains only SQLite placeholders.

    def write_csv(self, table: Table, path: pathlib.Path, start: int | None, *, should_overwrite: bool, archived: int):
        if should_overwrite:
            with (
                replacement(path) as file,
                open(file.handle(), "w", encoding="utf-8", newline="", closefd=False) as stream,
            ):
                writer = csv.writer(stream)
                if table.columns or len(table):
                    writer.writerow(table.columns)
                writer.writerows(export_csv_rows(table))
            return
        if start == len(table):
            return
        with path.open("a+b") as raw:
            end = raw.tell()
            if archived and not end:
                raise ValueError("The file lacks rows from a previous batch.")
            if end and start is None:
                with open(raw.fileno(), encoding="utf-8-sig", newline="", closefd=False) as stream:
                    stream.seek(0)
                    reader = csv.reader(stream, strict=True)
                    start = check_prefix(table, next(reader, ()), reader, "CSV", archived)
                if start == len(table):
                    return
            try:
                if end:
                    raw.seek(-1, os.SEEK_END)
                    if raw.read(1) not in (b"\n", b"\r"):
                        raw.write(b"\r\n")
                        raw.flush()
                with open(raw.fileno(), "a", encoding="utf-8", newline="", closefd=False) as stream:
                    writer = csv.writer(stream)
                    if not end and (table.columns or len(table)):
                        writer.writerow(table.columns)
                    writer.writerows(export_csv_rows(table, start or 0))
            except Exception:
                raw.truncate(end)
                raise

    def write_excel(
        self,
        table: Table,
        path: pathlib.Path,
        start: int | None,
        *,
        should_overwrite: bool,
        is_known: bool,
        stamp: FileStamp | None,
        archived: int,
    ):
        from openpyxl import Workbook, load_workbook

        if len(table) and not table.columns:
            raise ValueError("XLSX requires at least one column to store rows.")
        if len(table.columns) > XLSX_COLUMNS or archived + len(table) > XLSX_ROWS - HEADER_ROW:
            raise ValueError("The table exceeds the XLSX row or column limit.")
        if not should_overwrite and start == len(table):
            return
        is_empty = stamp is None or not stamp.size
        if archived and is_empty:
            raise ValueError("The file lacks rows from a previous batch.")
        if should_overwrite or is_empty:
            self.book = Workbook()
            start = 0
        elif self.book is None or not is_known:
            with path.open("rb") as stream:
                self.book = load_workbook(stream)
        sheet = self.book.active
        if start is None:
            saved = iter(sheet.values)
            header = next(saved, None)
            if archived and header is None:
                raise ValueError("The sheet lacks rows from a previous batch.")
            start = 0 if header is None else check_prefix(table, header, saved, "XLSX", archived)
            if header is not None and start == len(table):
                return
        if start == 0 and not archived:
            self.write_excel_row(sheet, HEADER_ROW, tuple(table.columns))
        for index, row in enumerate(export_rows(table, start), archived + start + HEADER_ROW + 1):
            self.write_excel_row(sheet, index, row)
        with replacement(path) as file, open(file.handle(), "wb", closefd=False) as stream:
            self.book.save(stream)

    @staticmethod
    def write_excel_row(sheet: Worksheet, index: int, row: Sequence):
        # openpyxl drops a row of empty cells, so empty text in the first cell keeps the row.
        if row and all(value is None for value in row):
            sheet.cell(index, 1, "")
        for column, value in enumerate(row, 1):
            target = sheet.cell(index, column, value)
            if isinstance(value, str):
                if len(value) > XLSX_CELL_LENGTH:
                    raise ValueError(f"An XLSX cell exceeds {XLSX_CELL_LENGTH:,} characters.")
                # The string type keeps text that starts with = as text.
                target.data_type = "s"
