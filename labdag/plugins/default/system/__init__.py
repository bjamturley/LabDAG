"""System dates, times, directories, and capture devices."""

import datetime
import os

import labdag as ld

DATES = {"YYYY-MM-DD": "%Y-%m-%d", "MM/DD/YYYY": "%m/%d/%Y", "DD.MM.YYYY": "%d.%m.%Y"}
TIMES = {"HH:MM:SS": "%H:%M:%S", "HH:MM:SS.ffffff": "%H:%M:%S.%f", "HH:MM": "%H:%M"}
DATETIMES = {f"{day} {hour}": f"{DATES[day]} {TIMES[hour]}" for day in DATES for hour in TIMES}


class Directory(ld.Node):
    """List files in a folder and its subfolders. Fire refresh to scan the folder again."""

    KIND = "labdag.directory"
    path = ld.FileInput(is_directory=True)
    refresh = ld.In(ld.Trigger)
    out = ld.Out(ld.List)

    def update(self, ports):
        if not self.path:
            self.out = []
            return

        def raise_error(error):
            raise error

        files = []
        for folder, _, names in os.walk(os.path.abspath(self.path), onerror=raise_error):
            for name in names:
                path = os.path.join(folder, name)
                if os.path.isfile(path):
                    files.append(path)
        self.out = sorted(files)


def stamped(name, base, formats, part):
    """Builds a kind of date or time that writes itself as text in a format of its own.

    `part` takes the kind's share of a datetime.
    """

    class Stamped(base):
        patterns = tuple(formats.values())
        format = patterns[0]

        def __str__(self):
            return self.strftime(self.format)

        def replace(self, *args, **parts):
            value = super().replace(*args, **parts)
            value.format = self.format
            return value

        def __reduce_ex__(self, protocol):
            return type(self).decode, (self.encode(self),)

        @classmethod
        def encode(cls, value):
            return {"iso": value.isoformat(), "format": getattr(value, "format", cls.format)}

        @classmethod
        def decode(cls, value):
            restored = cls.fromisoformat(value["iso"])
            pattern = value["format"]
            if pattern not in cls.patterns:
                raise ValueError(f"Unknown display format: {pattern!r}")
            restored.format = pattern
            return restored

        @classmethod
        def stamp(cls, value, format):
            """Copies a value of the base kind and gives the copy a format."""
            copy = cls.fromisoformat(value.isoformat())
            copy.format = format
            return copy

        @classmethod
        def now(cls):
            return cls.stamp(part(datetime.datetime.now()), cls.format)

        @classmethod
        def read(cls, text):
            """Reads a value from text in any of the formats, and keeps that format."""
            for format in cls.patterns:
                try:
                    return cls.stamp(part(datetime.datetime.strptime(text, format)), format)
                except ValueError:
                    continue
            raise ValueError(text)

    Stamped.__name__ = Stamped.__qualname__ = name
    return Stamped


Day = stamped("Day", datetime.date, DATES, datetime.datetime.date)
Hour = stamped("Hour", datetime.time, TIMES, datetime.datetime.time)
Moment = stamped("Moment", datetime.datetime, DATETIMES, lambda moment: moment)


def stamp_editor(port, send):
    """Pair text entry with a calendar, a time selector, or both."""
    from PyQt6.QtCore import QDate, QTime
    from PyQt6.QtWidgets import (
        QApplication,
        QCalendarWidget,
        QDialog,
        QDialogButtonBox,
        QFormLayout,
        QTimeEdit,
    )

    from labdag.widgets import beside, icon_button, line_editor

    kind = port.type.name
    label = "Choose " + ("date and time" if kind == "Datetime" else kind.lower())
    button = icon_button("clock" if kind == "Time" else "calendar", label)
    current = None

    def show(value):
        nonlocal current
        current = value
        display(value)

    def submit(value):
        show(value)
        send(value)

    edit, display = line_editor(port.type.parse, submit)

    def pick():
        value = current if current is not None else port.type.default
        initial = current if current is not None else datetime.datetime.now()
        dialog = QDialog(QApplication.activeWindow())
        dialog.setWindowTitle(label)
        layout = QFormLayout(dialog)
        if kind != "Time":
            calendar = QCalendarWidget()
            calendar.setDateRange(QDate(1, 1, 1), QDate(9999, 12, 31))
            calendar.setSelectedDate(QDate(initial.year, initial.month, initial.day))
            layout.addRow(calendar)
        if kind != "Date":
            clock = QTimeEdit(QTime(initial.hour, initial.minute, initial.second))
            clock.setDisplayFormat("HH:mm:ss")
            layout.addRow("&Time", clock)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            parts = {}
            if kind != "Time":
                day = calendar.selectedDate().toPyDate()
                parts.update(year=day.year, month=day.month, day=day.day)
            if kind != "Date":
                hour = clock.time().toPyTime()
                parts.update(hour=hour.hour, minute=hour.minute, second=hour.second)
            submit(value.replace(**parts))
        dialog.deleteLater()

    button.clicked.connect(pick)
    return beside(edit, button), show


def stamp_type(name, value, default, color):
    dtype = ld.DataType(
        name,
        default,
        color,
        parse=value.read,
        encode=value.encode,
        decode=value.decode,
    )
    ld.ui.register_editor(dtype, stamp_editor)
    ld.register_python_type(value, dtype)
    return dtype


DateType = Day.wire_type = stamp_type("Date", Day, Day(1970, 1, 1), "#26a69a")
TimeType = Hour.wire_type = stamp_type("Time", Hour, Hour(), "#00acc1")
DatetimeType = Moment.wire_type = stamp_type("Datetime", Moment, Moment(1970, 1, 1), "#5c6bc0")


def holder(kind_id, kind, value, formats):
    """Builds the node that holds a date or a time and sends it on in the chosen format.

    A trigger sets the value to the present.
    """

    class Holder(ld.Node):
        KIND = kind_id
        value = ld.In(kind)
        trigger = ld.In(ld.Trigger, place="header")
        format = ld.In(ld.Text, next(iter(formats)), choices=tuple(formats))
        out = ld.Out(kind, like="value")

        def __init__(self, graph):
            super().__init__(graph)
            self.values["value"] = value.now()

        def update(self, ports):
            current = value.now() if "trigger" in ports else self.value
            stamped = value.stamp(current, formats[self.format])
            if "trigger" in ports or str(stamped) != str(self.value):
                self.set_local("value", stamped)
            self.out = self.value

    Holder.__name__ = kind.name
    Holder.__doc__ = f"Holds a value of type {kind.name}. A trigger sets it to the present."
    return Holder


Date = holder("labdag.date", DateType, Day, DATES)
Time = holder("labdag.time", TimeType, Hour, TIMES)


class Datetime(ld.Node):
    """Joins a date and a time. A trigger sets both to the present."""

    KIND = "labdag.datetime"
    date = ld.In(DateType)
    time = ld.In(TimeType)
    trigger = ld.In(ld.Trigger, place="header")
    format = ld.In(ld.Text, next(iter(DATETIMES)), choices=tuple(DATETIMES))
    out = ld.Out(DatetimeType)

    def __init__(self, graph):
        super().__init__(graph)
        self.values.update(date=Day.now(), time=Hour.now())

    def update(self, ports):
        if "trigger" in ports:
            self.set_local("date", Day.now())
            self.set_local("time", Hour.now())
        joined = datetime.datetime.combine(self.date, self.time)
        self.out = Moment.stamp(joined, DATETIMES[self.format])
