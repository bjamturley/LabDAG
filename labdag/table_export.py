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
from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import date, time
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtCore import QIODevice, QSaveFile

from labdag.geometry import Point
from labdag.signals import Signal
from labdag.tables import Table, sql_identifier

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet

XLSX_COLUMNS = 16384
XLSX_ROWS = 1048576
XLSX_CELL_LENGTH = 32767


def cell(value: object) -> object:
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


def rows(table: Table, start: int = 0) -> Iterator[tuple[object, ...]]:
    """Gives the exported cells of each row. A column of numbers or text converts in one call."""
    if not table.columns:
        return (() for _ in range(start, len(table)))
    columns = (
        values[start:].tolist() if values.dtype.kind in "biufcUS" else map(cell, values[start:])
        for values in table.columns.values()
    )
    return zip(*columns, strict=True)


def csv_text(value: object) -> str:
    """Gives the text of a cell in a CSV file. None and NaN leave the cell empty."""
    blank = value is None or (isinstance(value, float) and math.isnan(value))
    return "" if blank else str(value)


def csv_rows(table: Table, start: int = 0) -> Iterator[tuple[str, ...]]:
    return (tuple(map(csv_text, row)) for row in rows(table, start))


def is_same_csv_cell(value: object, stored: str) -> bool:
    """Compare numeric fields by value and preserve the spelling of text fields."""
    if csv_text(value) == stored:
        return True
    if not (type(value) is int or type(value) is float or type(value) is complex) or value.imag:
        return False
    text = csv_text(value.real)
    if not text or not stored:
        return text == stored
    try:
        return Decimal(text) == Decimal(stored)
    except InvalidOperation:
        return False


def fingerprints(table: Table, count: int, file_format: str) -> tuple[bytes, ...]:
    """Hash native columns in bulk. Object columns need their exported scalar values."""
    digests = []
    for values in table.columns.values():
        prefix = values[:count]
        if values.dtype.hasobject:
            cells = map(cell, prefix)
            if file_format == "CSV":
                cells = map(csv_text, cells)
            column_bytes = pickle.dumps(tuple(cells), protocol=5)
        else:
            column_bytes = np.ascontiguousarray(prefix).view(np.uint8)
        digests.append(hashlib.sha256(column_bytes).digest())
    return tuple(digests)


@contextmanager
def replacement(path: pathlib.Path) -> Generator[int]:
    """Yields the descriptor of a new file that replaces the file at path when the block ends."""
    file = QSaveFile(str(path))
    if not file.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    yield file.handle()
    # The commit holds the GIL. This sync lets other threads run while the disk takes the data.
    os.fsync(file.handle())
    if not file.commit():
        raise OSError(file.errorString())


def verify_prefix(
    table: Table, header: Iterable[str | None], saved: Iterator[Sequence], file_format: str, archived: int
) -> int:
    if file_format == "XLSX":
        header = ("" if name is None else name for name in header)
    if tuple(table.columns) != tuple(header):
        raise ValueError("The saved columns differ. Turn on overwrite to replace the table.")
    for _ in range(archived):
        if next(saved, None) is None:
            raise ValueError("The file is missing rows from a previous batch.")
    count = 0
    incoming = rows(table)
    for count, cells in enumerate(saved, 1):
        stored = cells
        row = next(incoming, None)
        if row is None:
            raise ValueError(f"Row {archived + count} is missing. Turn on overwrite to replace the table.")
        if file_format == "CSV":
            is_match = len(row) == len(stored) and all(map(is_same_csv_cell, row, stored))
        else:
            if file_format == "XLSX":
                row = tuple(excel_value(v) for v in row)
                stored = tuple(excel_value(v) for v in stored)
            else:
                row = tuple(None if isinstance(v, float) and math.isnan(v) else v for v in row)
            is_match = row == tuple(stored)
        if not is_match:
            raise ValueError(f"Row {archived + count} differs. Turn on overwrite to replace the table.")
    return count


def excel_value(value: object) -> object:
    # XLSX stores numbers with up to 16 significant digits and empty text as blank.
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return float(format(value, ".16g")) if math.isfinite(value) else None
    return None if value == "" else value


class TableExport:
    """Keep progress for the active destination. Recheck the file after external changes."""

    def __init__(self):
        self.destination: tuple[pathlib.Path, str] | None = None
        self.position: tuple | None = None
        self.archived = 0
        self.stamp: tuple[int, int, int, int] | None = None
        self.db: sqlite3.Connection | None = None
        self.version: int | None = None
        self.book: Workbook | None = None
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

    def save(self, table: Table, path: str | pathlib.Path, file_format: str, *, overwrite: bool):
        path = pathlib.Path(path).absolute()
        if self.destination != (path, file_format):
            self.close()
            self.destination = path, file_format
            self.position = None
            self.archived = 0
        try:
            info = path.stat()
            stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        except FileNotFoundError:
            stamp = None
        if not overwrite and stamp is None and not len(table):
            return
        if (
            file_format == "SQLite"
            and self.db is not None
            and (stamp is None or self.stamp is None or stamp[:2] != self.stamp[:2])
        ):
            self.close()
        known = stamp is not None and stamp == self.stamp
        schema = tuple((name, values.dtype) for name, values in table.columns.items())

        archived = 0
        position = table.log_position
        if not overwrite and stamp and position and self.position and position[0] is self.position[0]:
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
                    known = known and version == self.version
                    start = self.start_row(
                        table, schema, file_format, known=known, overwrite=overwrite, archived=archived
                    )
                    self.write_sqlite(db, table, start, overwrite=overwrite, archived=archived)
                    self.version = version
            else:
                start = self.start_row(table, schema, file_format, known=known, overwrite=overwrite, archived=archived)
                if file_format == "CSV":
                    self.write_csv(table, path, start, overwrite=overwrite, archived=archived)
                else:
                    self.write_excel(
                        table, path, start, overwrite=overwrite, known=known, stamp=stamp, archived=archived
                    )
            if not overwrite and known and position == self.position and start == self.count == len(table):
                return
            self.position = position
            self.archived = archived
            self.count = len(table)
            self.schema = schema
            self.log_token = table.log_token
            self.digests = fingerprints(table, self.count, file_format) if self.log_token is None else None
            info = path.stat()
            self.stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        except Exception:
            self.stamp = None
            self.book = None
            raise

    def start_row(
        self,
        table: Table,
        schema: tuple[tuple[str, np.dtype], ...],
        file_format: str,
        *,
        known: bool,
        overwrite: bool,
        archived: int,
    ) -> int | None:
        if overwrite:
            return 0
        if known and (archived != self.archived or not self.count):
            same_columns = tuple(table.columns) == tuple(name for name, _ in self.schema)
            if same_columns and (archived >= self.archived):
                return 0
            return None
        if known and schema == self.schema and len(table) >= self.count:
            if table.log_token is not None and table.log_token is self.log_token:
                return self.count
            if self.digests is not None and fingerprints(table, self.count, file_format) == self.digests:
                return self.count
        return None

    def write_sqlite(self, db: sqlite3.Connection, table: Table, start: int | None, *, overwrite: bool, archived: int):
        if not table.columns:
            raise ValueError("SQLite requires at least one column.")
        if start is None:
            exists = db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'data' COLLATE NOCASE").fetchone()
            if archived and not exists:
                raise ValueError("The data table is missing rows from a previous batch.")
            if exists:
                with closing(db.execute("SELECT * FROM data")) as saved:
                    names = (c[0] for c in saved.description)
                    start = verify_prefix(table, names, saved, "SQLite", archived)
        if overwrite:
            db.execute("DROP TABLE IF EXISTS data")
        if overwrite or start is None:
            fields = ", ".join(map(sql_identifier, table.columns))
            db.execute(f"CREATE TABLE data ({fields})")
            start = 0
        if start < len(table):
            params = ", ".join("?" for _ in table.columns)
            db.executemany(f"INSERT INTO data VALUES ({params})", rows(table, start))  # noqa: S608 - params contains only SQLite placeholders.

    def write_csv(self, table: Table, path: pathlib.Path, start: int | None, *, overwrite: bool, archived: int):
        if overwrite:
            with (
                replacement(path) as handle,
                open(handle, "w", encoding="utf-8", newline="", closefd=False) as stream,
            ):
                writer = csv.writer(stream)
                if table.columns or len(table):
                    writer.writerow(table.columns)
                writer.writerows(csv_rows(table))
            return
        if start == len(table):
            return
        with path.open("a+b") as raw:
            end = raw.tell()
            if archived and not end:
                raise ValueError("The file is missing rows from a previous batch.")
            if end and start is None:
                with open(raw.fileno(), encoding="utf-8-sig", newline="", closefd=False) as stream:
                    stream.seek(0)
                    reader = csv.reader(stream, strict=True)
                    start = verify_prefix(table, next(reader, ()), reader, "CSV", archived)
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
                    writer.writerows(csv_rows(table, start or 0))
            except Exception:
                raw.truncate(end)
                raise

    def write_excel(
        self,
        table: Table,
        path: pathlib.Path,
        start: int | None,
        *,
        overwrite: bool,
        known: bool,
        stamp: tuple[int, int, int, int] | None,
        archived: int,
    ):
        from openpyxl import Workbook, load_workbook

        if len(table) and not table.columns:
            raise ValueError("XLSX requires at least one column to store rows.")
        if len(table.columns) > XLSX_COLUMNS or archived + len(table) > XLSX_ROWS - 1:
            raise ValueError("The table exceeds the XLSX row or column limit.")
        if not overwrite and start == len(table):
            return
        if archived and (stamp is None or not stamp[2]):
            raise ValueError("The file is missing rows from a previous batch.")
        if overwrite or stamp is None or not stamp[2]:
            self.book = Workbook()
            start = 0
        elif self.book is None or not known:
            with path.open("rb") as stream:
                self.book = load_workbook(stream)
        sheet = self.book.active
        if start is None:
            saved = iter(sheet.values)
            header = next(saved, None)
            if archived and header is None:
                raise ValueError("The sheet is missing rows from a previous batch.")
            start = 0 if header is None else verify_prefix(table, header, saved, "XLSX", archived)
            if header is not None and start == len(table):
                return
        if start == 0 and not archived:
            self.write_excel_row(sheet, 1, tuple(table.columns))
        for index, row in enumerate(rows(table, start), archived + start + 2):
            self.write_excel_row(sheet, index, row)
        with replacement(path) as handle, open(handle, "wb", closefd=False) as stream:
            self.book.save(stream)

    @staticmethod
    def write_excel_row(sheet: Worksheet, index: int, row: Sequence) -> None:
        if row and all(value is None for value in row):
            sheet.cell(index, 1, "")
        for column, value in enumerate(row, 1):
            target = sheet.cell(index, column, value)
            if isinstance(value, str):
                if len(value) > XLSX_CELL_LENGTH:
                    raise ValueError("An XLSX cell exceeds 32,767 characters.")
                target.data_type = "s"
