"""Sound, notifications, and files."""

import csv
import json
import logging
import pickle
import smtplib
import sqlite3
import ssl
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, time
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import formatdate
from functools import partial

import numpy as np
from PyQt6.QtCore import QIODevice, QSaveFile
from PyQt6.QtGui import QImageWriter
from PyQt6.QtWidgets import QApplication, QStyle, QSystemTrayIcon

import labdag as ld
from labdag.audio import SAMPLE_RATE, Audio, AudioType, samples, source_rate
from labdag.images import ImageType
from labdag.tables import column_labels, labeled_columns
from labdag.video import ImageBufferType, Mp4Recording

from .data import sql_identifier


class Speaker:
    """An open output device that plays the sound queued on it."""

    def __init__(self, device: int, channels: int):
        import sounddevice as sd

        self.channels = channels
        self.queued = deque()
        self.offset = 0
        self.lock = threading.Lock()
        self.stream = sd.OutputStream(
            device=device,
            samplerate=SAMPLE_RATE,
            channels=channels,
            dtype="float32",
            callback=self.play,
        )
        self.stream.start()

    def queue(self, sound):
        data = samples(sound)
        if not len(data):
            return
        frames = data[:, None] if data.ndim == 1 else data
        if frames.shape[1] != self.channels:
            mono = frames.mean(axis=1, keepdims=True) if frames.shape[1] > 1 else frames
            frames = np.broadcast_to(mono, (len(mono), self.channels))
        rate = source_rate(sound)
        count = max(1, round(len(frames) * SAMPLE_RATE / rate))
        clip = frames.copy(), rate, count
        with self.lock:
            self.queued.append(clip)

    def play(self, out, frames, time, status):
        """Fills the next block of the stream from the queued sound, then with silence."""
        filled = 0
        with self.lock:
            while filled < frames and self.queued:
                data, rate, length = self.queued[0]
                size = min(frames - filled, length - self.offset)
                target = out[filled : filled + size]
                if rate == SAMPLE_RATE:
                    target[:] = data[self.offset : self.offset + size]
                else:
                    # Interpolate only the frames that the output device requests.
                    positions = (self.offset + np.arange(size)) * (rate / SAMPLE_RATE)
                    positions = np.minimum(positions, len(data) - 1)
                    left = positions.astype(np.intp)
                    right = np.minimum(left + 1, len(data) - 1)
                    start = data[left]
                    target[:] = start + (data[right] - start) * (positions - left)[:, None]
                filled += size
                self.offset += size
                if self.offset == length:
                    self.queued.popleft()
                    self.offset = 0
        out[filled:] = 0


class Device(ld.In):
    """A saved device name remains editable when the device is offline."""

    def restore(self, value):
        if not isinstance(value, str):
            raise ValueError("Expected an audio device name.")
        return value


class Speakers(ld.Node):
    """Plays clips at their own rate and plain arrays at 48,000 Hz on the chosen speakers.

    Stereo outputs preserve stereo clips. Other channel layouts mix down to mono.
    """

    sound = ld.In(AudioType)
    speakers = ld.Stack(device=ld.In(ld.Text))

    def __init__(self, graph):
        super().__init__(graph)
        self.devices = {}
        default = ""
        try:
            import sounddevice as sd

            host = sd.default.hostapi
            self.devices = {
                device["name"]: (index, min(2, device["max_output_channels"]))
                for index, device in enumerate(sd.query_devices())
                if device["hostapi"] == host and device["max_output_channels"]
            }
            default_index = sd.default.device[1]
            default = next(
                (name for name, (i, _) in self.devices.items() if i == default_index), ""
            )
        except Exception as error:
            logging.getLogger(__name__).warning("Audio device discovery failed: %s", error)
        choices = tuple(self.devices)
        if not default:
            choices = ("", *choices)
        self.ports = self.ports | {
            "speakers": ld.Stack(device=Device(ld.Text, default, choices=choices))
        }

    def start(self):
        # The open speaker for each chosen device name.
        self.open = {}

    def update(self, ports):
        chosen = {speaker.device for speaker in self.speakers}
        for device in self.open.keys() - chosen:
            self.open.pop(device).stream.close()
        for device in chosen - self.open.keys():
            if device not in self.devices:
                raise ValueError(f"No available audio output for {device!r}.")
            self.open[device] = Speaker(*self.devices[device])
        if "sound" not in ports or self.sound is None:
            return
        for speaker in self.open.values():
            speaker.queue(self.sound)

    def stop(self):
        for speaker in self.open.values():
            speaker.stream.close()


class Notification(ld.Node):
    """Shows each incoming text or number as a system notification."""

    text = ld.In(ld.Number | ld.Text, "")

    def start(self):
        icon = QApplication.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation)
        self.tray = QSystemTrayIcon(icon)
        self.tray.show()

    def update(self, ports):
        if "text" in ports:
            self.tray.showMessage("LabDAG", str(self.text))

    def stop(self):
        self.tray.hide()


class Email(ld.Node):
    """Send a plain-text email to one address when the send trigger fires.

    Enter the SMTP host, port, and sender address. For a server that requires login,
    enter the username and password. Reenter the password when you reopen the graph.
    Port 465 uses implicit TLS. Other ports use STARTTLS.
    """

    host = ld.In(ld.Text)
    port = ld.In(ld.Number, 587)
    sender = ld.In(ld.Text)
    username = ld.In(ld.Text)
    password = ld.In(ld.Text, masked=True, persist=False)
    to = ld.In(ld.Text)
    subject = ld.In(ld.Text, "LabDAG")
    body = ld.In(ld.Text)
    send = ld.In(ld.Trigger)

    def start(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Email")

    def update(self, ports):
        if "send" not in ports:
            return
        recipient = (self.to or "").strip()
        if not recipient:
            raise ValueError("Enter a recipient address.")
        host = (self.host or "").strip()
        sender = (self.sender or "").strip()
        if not host:
            raise ValueError("Enter the SMTP host.")
        if not sender:
            raise ValueError("Enter the sender address.")
        port = self.port
        if port is None or not 1 <= port <= 65535 or int(port) != port:
            raise ValueError("SMTP port must be a whole number from 1 to 65535.")
        if bool(self.username) != bool(self.password):
            raise ValueError("Enter both a username and a password for SMTP login.")

        message = EmailMessage()
        message["From"] = Address(addr_spec=sender)
        message["To"] = Address(addr_spec=recipient)
        message["Subject"] = self.subject
        message["Date"] = formatdate(localtime=True)
        message.set_content(self.body)
        self.executor.submit(self.deliver, message, host, int(port), self.username, self.password)

    def deliver(self, message, host, port, username, password):
        try:
            context = ssl.create_default_context()
            if port == 465:
                connection = smtplib.SMTP_SSL(host, port, timeout=15, context=context)
            else:
                connection = smtplib.SMTP(host, port, timeout=15)
            with connection as smtp:
                if port != 465:
                    smtp.starttls(context=context)
                if username:
                    smtp.login(username, password)
                smtp.send_message(message)
        except Exception as error:
            self.graph.queue(partial(self.graph.failed, f"Email: {error}"))

    def stop(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


def cell(value):
    """Encode a NumPy array as JSON text for a cell."""
    return json.dumps(value.tolist()) if isinstance(value, np.ndarray) else value


class SaveCSV(ld.Node):
    """Adds a line to the CSV file at `path` when any column receives a value.

    The line holds the latest value of every column. The first line of the file holds the labels.
    A column without a label takes the name of the type it receives. Each row follows the file's
    header. Columns with the same label fill its matching fields in stack-key order.
    """

    path = ld.In(ld.Path)
    columns = labeled_columns()

    def start(self):
        self.file = None

    def update(self, ports):
        if "path" in ports:
            self.stop()
        if not any(port.endswith(".value") for port in ports):
            return
        if not self.path:
            raise ValueError("Missing file path.")
        if not self.file:
            self.file = open(self.path, "a+", encoding="utf-8", newline="")  # noqa: SIM115
        columns = self.columns
        names = column_labels(columns)
        self.file.seek(0)
        header = next(csv.reader(self.file), None)
        if header is not None and sorted(header) != sorted(names):
            raise ValueError("CSV columns differ from the file header. Choose a new file.")
        self.file.seek(0, 2)
        lines = csv.writer(self.file)
        if header is None:
            header = names
            lines.writerow(header)
        values = defaultdict(deque)
        for _, name, column in sorted(zip(self.stacks["columns"], names, columns, strict=True)):
            values[name].append(cell(column.value))
        lines.writerow(values[name].popleft() for name in header)
        self.file.flush()

    def stop(self):
        if self.file:
            self.file.close()
            self.file = None


class SaveSQLite(ld.Node):
    """Append one row to a SQLite table when any column receives a value.

    The first row creates the table if needed. Give each column a distinct label.
    A blank label uses the wire type. Lists, arrays, and JSON objects use JSON text.
    Dates and times use ISO 8601 text.
    """

    path = ld.In(ld.Path)
    table = ld.In(ld.Text, "data")
    columns = labeled_columns()

    def update(self, ports):
        if not any(port.endswith(".value") for port in ports):
            return
        if not self.path:
            raise ValueError("Missing file path.")
        table = sql_identifier(self.table)
        columns = self.columns
        names = column_labels(columns)
        if len({name.casefold() for name in names}) != len(names):
            raise ValueError("Give each SQLite column a distinct label.")
        fields = ", ".join(sql_identifier(name) for name in names)
        values = []
        for column in columns:
            value = cell(column.value)
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, list | dict):
                value = json.dumps(value)
            elif isinstance(value, date | time):
                value = value.isoformat()
            values.append(value)
        placeholders = ", ".join("?" for _ in values)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN")
            db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({fields})")
            db.execute(f"INSERT INTO {table} ({fields}) VALUES ({placeholders})", values)


class SaveAudio(ld.Node):
    """Records incoming Audio clips or sample arrays to one file per play session.

    Clips supply their own sample rate. Arrays use the sample rate input. The first block
    starts a new recording. A pause or path change saves the completed file. Each row holds
    one frame, with a sample from -1 to 1 per channel.
    """

    sound = ld.In(AudioType)
    path = ld.In(ld.Path)
    format = ld.In(ld.Text, "WAV", choices=("WAV", "FLAC", "OGG"))
    sample_rate = ld.In(ld.Number, SAMPLE_RATE)

    def start(self):
        self.file = None

    def update(self, ports):
        if self.file is not None and self.path != self.file.fileName():
            self.stop()
        if "sound" not in ports or self.sound is None:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        clip = self.sound
        sample_rate = clip.sample_rate if isinstance(clip, Audio) else self.sample_rate
        if not float(sample_rate).is_integer() or sample_rate <= 0:
            raise ValueError("Sample rate must be a positive whole number.")
        data = samples(clip)
        if not np.isfinite(data).all():
            raise ValueError("Audio samples must be finite real numbers.")
        if not len(data):
            return
        channels = 1 if data.ndim == 1 else data.shape[1]
        if self.file is None:
            import soundfile as sf

            subtype = {"WAV": "PCM_16", "FLAC": "PCM_16", "OGG": "VORBIS"}[self.format]
            file = QSaveFile(self.path)
            if not file.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(file.errorString())
            # QSaveFile owns the descriptor. The encoder uses Python's seekable file interface.
            stream = open(file.handle(), "wb", buffering=0, closefd=False)  # noqa: SIM115
            self.encoder = sf.SoundFile(
                stream, "w", int(sample_rate), channels, subtype=subtype, format=self.format
            )
            self.file = file
        elif (self.format, sample_rate, channels) != (
            self.encoder.format,
            self.encoder.samplerate,
            self.encoder.channels,
        ):
            raise ValueError(
                "Choose a new path for a different format, sample rate, or channel count."
            )
        try:
            self.encoder.write(np.clip(data, -1, 1))
        except Exception:
            file, self.file = self.file, None
            file.cancelWriting()
            self.encoder.close()
            raise

    def stop(self):
        if self.file is not None:
            file, self.file = self.file, None
            self.encoder.close()
            if not file.commit():
                raise OSError(file.errorString())


class SaveImage(ld.Node):
    """Saves each incoming image to the chosen path, replacing the previous image."""

    image = ld.In(ImageType)
    path = ld.In(ld.Path)
    format = ld.In(ld.Text, "PNG", choices=("PNG", "JPEG", "BMP"))

    def update(self, ports):
        if "image" not in ports or self.image is None:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        file = QSaveFile(self.path)
        if not file.open(QIODevice.OpenModeFlag.WriteOnly):
            raise OSError(file.errorString())
        writer = QImageWriter(file, self.format.encode("ascii"))
        if not writer.write(self.image):
            raise OSError(writer.errorString())
        if not file.commit():
            raise OSError(file.errorString())


class SaveVideo(ld.Node):
    """Records incoming images to MP4 or saves a snapshot of an image buffer.

    Set fps to match the image source. A pause, disconnect, or path change finishes the recording.
    With a buffer, save writes the frames it holds at its own frame rate.
    Each completed recording replaces the file at path.
    """

    image = ld.In(ImageType)
    buffer = ld.In(ImageBufferType)
    path = ld.In(ld.Path)
    fps = ld.In(ld.Number, 30)
    save = ld.In(ld.Trigger)
    recording = None

    def hidden_ports(self):
        if self.buffer is not None or self.graph.sources(self, "buffer"):
            return {"fps"}
        if self.image is not None or self.graph.sources(self, "image"):
            return {"save"}
        return set()

    def update(self, ports):
        if self.recording and (
            self.recording.path != self.path or self.values[self.input_port] is None
        ):
            self.stop()
        if self.image is not None or self.graph.sources(self, "image"):
            if self.buffer is not None or self.graph.sources(self, "buffer"):
                self.stop()
                raise ValueError("Connect either an image or an image buffer to Save Video.")
            if "image" in ports and self.image is not None:
                if self.recording is None:
                    self.recording = Mp4Recording(
                        self.path, self.fps, (self.image.copy(),), self.report_error
                    )
                    self.input_port = "image"
                elif self.fps != self.recording.fps:
                    raise ValueError("Choose a new path to change the frame rate.")
                else:
                    self.recording.send(self.image.copy())
            return

        if "save" in ports:
            if self.buffer is None or not self.buffer.frames:
                raise ValueError("The image buffer is empty.")
            self.stop()
            self.recording = Mp4Recording(
                self.path, self.buffer.fps, self.buffer.frames, self.report_error, snapshot=True
            )
            self.input_port = "buffer"

    def report_error(self, message):
        self.graph.queue(partial(self.graph.failed, f"SaveVideo: {message}"))

    def stop(self):
        if self.recording is not None:
            self.recording.close()
            self.recording = None


class SaveRaw(ld.Node):
    """Appends each incoming value as an independent binary pickle record at the chosen path."""

    value = ld.In(ld.Any)
    path = ld.In(ld.Path)

    def update(self, ports):
        if "value" not in ports:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        record = pickle.dumps(self.value, protocol=pickle.HIGHEST_PROTOCOL)
        with open(self.path, "ab", buffering=0) as file:
            start = file.tell()
            try:
                if file.write(record) != len(record):
                    raise OSError("Incomplete raw record.")
            except OSError:
                file.truncate(start)
                raise
