"""System dates, times, directories, and capture devices."""

from __future__ import annotations

import datetime as dt
import os
import pathlib
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Self, SupportsIndex, TypeVar

import labdag as ld

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget

DATES = {"YYYY-MM-DD": "%Y-%m-%d", "MM/DD/YYYY": "%m/%d/%Y", "DD.MM.YYYY": "%d.%m.%Y"}
TIMES = {"HH:MM:SS": "%H:%M:%S", "HH:MM:SS.ffffff": "%H:%M:%S.%f", "HH:MM": "%H:%M"}
DATETIMES = {f"{date} {time}": f"{DATES[date]} {TIMES[time]}" for date in DATES for time in TIMES}

# The value of a Date or a Time input.
TemporalT = TypeVar("TemporalT", bound=dt.date | dt.time)


class Directory(ld.Node):
    """List files in a folder and its subfolders. Fire refresh to scan the folder again."""

    KIND = "labdag.directory"
    path = ld.FileInput(is_directory=True)
    refresh = ld.In(ld.Trigger)
    out = ld.Out(ld.List)

    def update(self, _ports: set[str]):
        if not self.path:
            self.out = []
            return

        def raise_error(error: OSError):
            raise error

        files = []
        for folder, _, names in os.walk(pathlib.Path(self.path).absolute(), onerror=raise_error):
            for name in names:
                path = pathlib.Path(folder, name)
                if path.is_file():
                    files.append(str(path))
        self.out = sorted(files)


class Stamp:
    """A date or time that writes itself as text in a format of its own.

    A subclass names a date, time, or datetime class as its next base, which supplies the
    methods that this class declares.
    """

    # The formats that read() accepts. The first is the default format.
    patterns: ClassVar[tuple[str, ...]]
    format: str
    wire_type: ClassVar[ld.DataType]
    strftime: Callable[[str], str]
    isoformat: Callable[..., str]
    replace: Callable[..., Self]
    fromisoformat: ClassVar[Callable[[str], Self]]

    def __str__(self) -> str:
        return self.strftime(self.format)

    def __reduce_ex__(
        self, protocol: SupportsIndex, /
    ) -> tuple[Callable[[dict[str, str]], Self], tuple[dict[str, str]]]:
        return type(self).decode, (self.encode(self),)

    @staticmethod
    def extract_part(moment: dt.datetime) -> dt.date | dt.time:
        """Returns the part of a datetime that this class holds."""
        raise NotImplementedError

    @classmethod
    def encode(cls, value: Stamp | dt.date | dt.time) -> dict[str, str]:
        return {"iso": value.isoformat(), "format": value.format if isinstance(value, Stamp) else cls.format}

    @classmethod
    def decode(cls, value: dict[str, str]) -> Self:
        restored = cls.fromisoformat(value["iso"])
        pattern = value["format"]
        if pattern not in cls.patterns:
            raise ValueError(f"Unknown display format: {pattern!r}")
        restored.format = pattern
        return restored

    @classmethod
    def stamp(cls, value: Stamp | dt.date | dt.time, pattern: str) -> Self:
        """Copies a value of the base class and gives the copy a format."""
        copy = cls.fromisoformat(value.isoformat())
        copy.format = pattern
        return copy

    @classmethod
    def now(cls, tz: dt.tzinfo | None = None) -> Self:
        return cls.stamp(cls.extract_part(dt.datetime.now(tz)), cls.format)

    @classmethod
    def read(cls, text: str) -> Self:
        """Reads a value from text in any of the formats, and keeps that format."""
        for pattern in cls.patterns:
            try:
                return cls.stamp(cls.extract_part(dt.datetime.strptime(text, pattern)), pattern)
            except ValueError:
                continue
        raise ValueError(text)


class DateStamp(Stamp, dt.date):
    patterns = tuple(DATES.values())
    format = patterns[0]

    @staticmethod
    def extract_part(moment: dt.datetime) -> dt.date:
        return moment.date()


class TimeStamp(Stamp, dt.time):
    patterns = tuple(TIMES.values())
    format = patterns[0]

    @staticmethod
    def extract_part(moment: dt.datetime) -> dt.time:
        return moment.time()


class DatetimeStamp(Stamp, dt.datetime):
    patterns = tuple(DATETIMES.values())
    format = patterns[0]

    @staticmethod
    def extract_part(moment: dt.datetime) -> dt.datetime:
        return moment


def make_stamp_editor(
    stamp_class: type[Stamp], port: ld.In, send: Callable[[object], object]
) -> tuple[QWidget, Callable[[object], None]]:
    """Pair text entry with a calendar, a time selector, or both."""
    from PyQt6.QtCore import QDate, QTime  # noqa: PLC0415 - Load the Qt preview or editor only when requested.
    from PyQt6.QtWidgets import (  # noqa: PLC0415 - Load the Qt preview or editor only when requested.
        QApplication,
        QCalendarWidget,
        QDialog,
        QDialogButtonBox,
        QFormLayout,
        QTimeEdit,
    )

    from labdag.widgets import make_icon_button, make_line_editor, place_side_by_side  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

    type_name = port.type.name
    label = "Choose " + ("date and time" if type_name == "Datetime" else type_name.lower())
    button = make_icon_button("clock" if type_name == "Time" else "calendar", label)
    current = None

    def show(value: object):
        nonlocal current
        current = value
        display(value)

    def submit(value: object):
        show(value)
        send(value)

    edit, display = make_line_editor(stamp_class.read, submit)

    def pick():
        # A blank value of the stamp class completes the picked parts while the input lacks a value.
        blank = stamp_class.stamp(stamp_class.extract_part(dt.datetime.min), stamp_class.format)
        value = current if isinstance(current, Stamp) else blank
        now = dt.datetime.now()
        initial_day = current if isinstance(current, dt.date) else now
        initial_time = current if isinstance(current, dt.datetime | dt.time) else now
        dialog = QDialog(QApplication.activeWindow())
        dialog.setWindowTitle(label)
        layout = QFormLayout(dialog)
        if type_name != "Time":
            calendar = QCalendarWidget()
            calendar.setDateRange(dt.date.min, dt.date.max)
            calendar.setSelectedDate(QDate(initial_day.year, initial_day.month, initial_day.day))
            layout.addRow(calendar)
        if type_name != "Date":
            clock = QTimeEdit(QTime(initial_time.hour, initial_time.minute, initial_time.second))
            clock.setDisplayFormat("HH:mm:ss")
            layout.addRow("&Time", clock)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            parts = {}
            if type_name != "Time":
                date = calendar.selectedDate().toPyDate()
                parts.update(year=date.year, month=date.month, day=date.day)
            if type_name != "Date":
                time = clock.time().toPyTime()
                parts.update(hour=time.hour, minute=time.minute, second=time.second)
            submit(stamp_class.stamp(value.replace(**parts), value.format))
        dialog.deleteLater()

    button.clicked.connect(pick)
    return place_side_by_side(edit, button), show


def register_stamp(stamp_class: type[Stamp], wire_type: ld.DataType):
    """Gives a date or time class its wire type and an editor for its values."""
    stamp_class.wire_type = wire_type
    ld.ui.register_editor(wire_type, partial(make_stamp_editor, stamp_class))
    ld.register_python_type(stamp_class, wire_type)


DateType: ld.DataType[dt.date] = ld.DataType(
    "Date", DateStamp(1970, 1, 1), "#26a69a", parse=DateStamp.read, encode=DateStamp.encode, decode=DateStamp.decode
)
TimeType: ld.DataType[dt.time] = ld.DataType(
    "Time", TimeStamp(), "#00acc1", parse=TimeStamp.read, encode=TimeStamp.encode, decode=TimeStamp.decode
)
DatetimeType: ld.DataType[dt.datetime] = ld.DataType(
    "Datetime",
    DatetimeStamp(1970, 1, 1),
    "#5c6bc0",
    parse=DatetimeStamp.read,
    encode=DatetimeStamp.encode,
    decode=DatetimeStamp.decode,
)
register_stamp(DateStamp, DateType)
register_stamp(TimeStamp, TimeType)
register_stamp(DatetimeStamp, DatetimeType)


def make_holder(
    kind: str, wire_type: ld.DataType[TemporalT], stamp_class: type[Stamp], formats: dict[str, str]
) -> type[ld.Node]:
    """Builds the node that holds a date or a time and sends it on in the chosen format.

    A trigger sets the value to the present.
    """

    class Holder(ld.Node):
        KIND = kind
        value = ld.In(wire_type)
        trigger = ld.In(ld.Trigger, place="header")
        format = ld.In(ld.Text, next(iter(formats)), choices=tuple(formats), is_required=True)
        out = ld.Out(wire_type, like="value")

        def __init__(self, graph: ld.Graph):
            super().__init__(graph)
            self.values["value"] = stamp_class.now()

        def update(self, ports: set[str]):
            current = stamp_class.now() if "trigger" in ports else self.value
            if current is None:
                self.out = None
                return
            stamped = stamp_class.stamp(current, formats[self.format])
            if "trigger" in ports or str(stamped) != str(self.value):
                self.set_local("value", stamped)
            self.out = self.value

    Holder.__name__ = wire_type.name
    Holder.__doc__ = f"Holds a value of type {wire_type.name}. A trigger sets it to the present."
    return Holder


Date = make_holder("labdag.date", DateType, DateStamp, DATES)
Time = make_holder("labdag.time", TimeType, TimeStamp, TIMES)


class Datetime(ld.Node):
    """Joins a date and a time. A trigger sets both to the present."""

    KIND = "labdag.datetime"
    date = ld.In(DateType)
    time = ld.In(TimeType)
    trigger = ld.In(ld.Trigger, place="header")
    format = ld.In(ld.Text, next(iter(DATETIMES)), choices=tuple(DATETIMES), is_required=True)
    out = ld.Out(DatetimeType)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.values.update(date=DateStamp.now(), time=TimeStamp.now())

    def update(self, ports: set[str]):
        if "trigger" in ports:
            self.set_local("date", DateStamp.now())
            self.set_local("time", TimeStamp.now())
        if self.date is None or self.time is None:
            self.out = None
            return
        joined = dt.datetime.combine(self.date, self.time)
        self.out = DatetimeStamp.stamp(joined, DATETIMES[self.format])
