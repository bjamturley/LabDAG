"""Sound, notifications, and files."""

from __future__ import annotations

import io
import logging
import pathlib
import pickle
import smtplib
import ssl
import threading
from collections import deque
from datetime import timedelta
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import formatdate
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtCore import QIODevice, QSaveFile
from PyQt6.QtGui import QImage, QImageWriter
from PyQt6.QtWidgets import QApplication, QStyle, QSystemTrayIcon

import labdag as ld
from labdag.files import replacement
from labdag.media.images import ImageType
from labdag.media.video import ImageBuffer, ImageBufferType, Mp4Recording
from labdag.node import SaveQueue
from labdag.signals import SAMPLE_RATE, Signal, SignalType
from labdag.table_export import TableExport
from labdag.tables import TableType

from ._devices import Device
from .networking import to_port_number

if TYPE_CHECKING:
    import soundfile as sf

# Seconds that an SMTP socket operation waits on the server before it raises a timeout. smtplib applies one timeout
# to every command, so this value matches the longest client timeout in RFC 5321 section 4.5.3.2: 10 minutes for
# the reply after the message body.
SMTP_TIMEOUT_SECONDS = timedelta(minutes=10).total_seconds()
# The most output channels that Speakers opens on a device: stereo.
SPEAKER_CHANNELS = 2


class Speaker:
    """An open output device that plays each sound in its queue."""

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
        try:
            self.stream.start()
        except Exception:
            self.stream.close()
            raise

    def queue(self, sound: Signal | np.ndarray):
        source = Signal.wrap(sound)
        samples = source.samples
        if not len(samples):
            return
        frames = samples[:, None] if samples.ndim == 1 else samples
        if frames.shape[1] != self.channels:
            mono = frames.mean(axis=1, keepdims=True) if frames.shape[1] > 1 else frames
            frames = np.broadcast_to(mono, (len(mono), self.channels))
        rate = source.sample_rate
        length = max(1, round(len(frames) * SAMPLE_RATE / rate))
        clip = frames.copy(), rate, length
        with self.lock:
            self.queued.append(clip)

    def play(self, out: np.ndarray, frames: int, _time: object, _status: object):
        """Fills the next block of the stream from the queued sound, then with silence."""
        filled = 0
        with self.lock:
            while filled < frames and self.queued:
                samples, rate, length = self.queued[0]
                size = min(frames - filled, length - self.offset)
                target = out[filled : filled + size]
                if rate == SAMPLE_RATE:
                    target[:] = samples[self.offset : self.offset + size]
                else:
                    # Interpolate only the frames that the output device requests.
                    positions = (self.offset + np.arange(size)) * (rate / SAMPLE_RATE)
                    positions = np.minimum(positions, len(samples) - 1)
                    left = positions.astype(np.intp)
                    right = np.minimum(left + 1, len(samples) - 1)
                    start = samples[left]
                    target[:] = start + (samples[right] - start) * (positions - left)[:, None]
                filled += size
                self.offset += size
                if self.offset == length:
                    self.queued.popleft()
                    self.offset = 0
        out[filled:] = 0


class Speakers(ld.Node):
    """Plays signals at their own rate and plain arrays at 48,000 Hz on the chosen speakers.

    Stereo outputs preserve stereo signals. Other channel layouts mix down to mono.
    """

    KIND = "labdag.speakers"
    sound = ld.In(SignalType)
    speakers = ld.Stack(device=Device(ld.Text))

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.devices = {}
        default = ""
        try:
            import sounddevice as sd

            host = sd.default.hostapi
            self.devices = {
                device["name"]: (index, min(SPEAKER_CHANNELS, device["max_output_channels"]))
                for index, device in enumerate(sd.query_devices())
                if device["hostapi"] == host and device["max_output_channels"]
            }
            default_index = sd.default.device[1]
            default = next((name for name, (index, _) in self.devices.items() if index == default_index), "")
        except Exception as error:  # noqa: BLE001 - Device discovery can fail in the native audio driver.
            logging.getLogger(__name__).warning("Audio device discovery failed: %s", error)
        choices = tuple(self.devices)
        if not default:
            choices = ("", *choices)
        self.set_stack_choices("speakers", "device", choices, default)
        self.open_speakers = {}

    def start(self):
        chosen = {entry.device for entry in self.speakers}
        for device in self.open_speakers.keys() - chosen:
            self.open_speakers.pop(device).stream.close()
        for device in chosen - self.open_speakers.keys():
            if device not in self.devices:
                raise ValueError(f"No available audio output for {device!r}.")
            self.open_speakers[device] = Speaker(*self.devices[device])

    def update(self, ports: set[str]):
        if "speakers" in ports or any(entry.has_changed(ports, "device") for entry in self.speakers):
            self.graph.call(self.start)
        if "sound" not in ports or self.sound is None:
            return
        for speaker in self.open_speakers.values():
            speaker.queue(self.sound)

    def stop(self):
        for speaker in self.open_speakers.values():
            speaker.stream.close()
        self.open_speakers.clear()


class Notification(ld.Node):
    """Shows each incoming text or number as a system notification."""

    KIND = "labdag.notification"
    text = ld.In(ld.Number | ld.Text, "")

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.tray = None

    def start(self):
        style = QApplication.style()
        if style is None:
            return
        self.tray = QSystemTrayIcon(style.standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation))
        self.tray.show()

    def update(self, ports: set[str]):
        if "text" in ports and self.tray is not None:
            self.tray.showMessage("LabDAG", str(self.text))

    def stop(self):
        if self.tray is not None:
            self.tray.hide()
            self.tray = None


class Email(ld.Node):
    """Send a plain-text email to one address when the send trigger fires.

    Enter the SMTP host, port, and sender address. For a server that requires login,
    enter the username and password. The graph file stores the password as plain text.
    Port 465 uses implicit TLS. Other ports use STARTTLS.
    """

    KIND = "labdag.email"
    host = ld.In(ld.Text)
    port = ld.In(ld.Number, 587)
    sender = ld.In(ld.Text)
    username = ld.In(ld.Text)
    password = ld.In(ld.Text)
    to = ld.In(ld.Text)
    subject = ld.In(ld.Text, "LabDAG")
    body = ld.In(ld.Text, is_multiline=True)
    send = ld.In(ld.Trigger)

    def update(self, ports: set[str]):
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
        port = to_port_number(self.port)
        username, password = self.username or "", self.password or ""
        if bool(username) != bool(password):
            raise ValueError("Enter both a username and a password for SMTP login.")

        message = EmailMessage()
        message["From"] = Address(addr_spec=sender)
        message["To"] = Address(addr_spec=recipient)
        message["Subject"] = self.subject
        message["Date"] = formatdate(localtime=True)
        message.set_content(self.body)
        self.run_in_background(partial(self.deliver, message, host, port, username, password))

    @staticmethod
    def deliver(message: EmailMessage, host: str, port: int, username: str, password: str):
        context = ssl.create_default_context()
        if port == smtplib.SMTP_SSL_PORT:
            connection = smtplib.SMTP_SSL(host, port, timeout=SMTP_TIMEOUT_SECONDS, context=context)
        else:
            connection = smtplib.SMTP(host, port, timeout=SMTP_TIMEOUT_SECONDS)
        with connection as smtp:
            if port != smtplib.SMTP_SSL_PORT:
                smtp.starttls(context=context)
            if username:
                smtp.login(username, password)
            smtp.send_message(message)


class SaveTable(ld.Node):
    """Append new rows from a growing table. Existing rows and column names must match.

    Clear the source Table to start a new batch and keep the saved rows.
    Turn on overwrite to save the whole table, including edits and deletions.
    CSV and XLSX replace the file. SQLite replaces the data table in the database.
    A worker thread writes the rows. A pause waits until the file holds them all.
    """

    KIND = "labdag.save_table"
    table = ld.In(TableType)
    path = ld.In(ld.Path)
    format = ld.In(ld.Text, "CSV", choices=("CSV", "SQLite", "XLSX"), is_required=True)
    overwrite = ld.In(ld.Bool, default=False)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.saves = SaveQueue(self)
        self.export = TableExport()

    def update(self, ports: set[str]):
        should_replace = self.overwrite and "overwrite" in ports
        if self.table is None or ("table" not in ports and not should_replace):
            return
        if not self.path:
            raise ValueError("Missing file path.")
        should_overwrite = bool(self.overwrite)
        # A later snapshot of a batch holds the rows of an earlier one, and takes its place.
        batch = self.path, self.format, should_overwrite, self.table.log_position
        self.saves.add(
            batch, partial(self.export.save, self.table, self.path, self.format, should_overwrite=should_overwrite)
        )

    def stop(self):
        try:
            self.saves.finish()
        finally:
            self.export.close()


class SaveAudio(ld.Node):
    """Records incoming signals or sample arrays to one file per play session.

    Signals supply their own sample rate. Arrays use the sample rate input. The first block
    starts a new recording. A pause or path change saves the completed file. Each row holds
    one frame, with a sample from -1 to 1 per channel.
    """

    KIND = "labdag.save_audio"
    sound = ld.In(SignalType)
    path = ld.In(ld.Path)
    format = ld.In(ld.Text, "WAV", choices=("WAV", "FLAC", "OGG"), is_required=True)
    sample_rate = ld.In(ld.Number, SAMPLE_RATE, is_required=True)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.encoder: sf.SoundFile | None = None
        self.file: QSaveFile | None = None

    def open_recording(self, path: str, first: Signal) -> tuple[QSaveFile, sf.SoundFile]:
        """Open the file and its encoder once the first audio block supplies its rate and channel count."""
        import soundfile as sf

        subtype = {"WAV": "PCM_16", "FLAC": "PCM_16", "OGG": "VORBIS"}[self.format]
        file = QSaveFile(path)
        if not file.open(QIODevice.OpenModeFlag.WriteOnly):
            raise OSError(file.errorString())
        # QSaveFile owns the descriptor. The encoder writes through a raw, seekable Python file on it.
        stream = io.FileIO(file.handle(), "wb", closefd=False)
        try:
            encoder = sf.SoundFile(
                stream,
                "w",
                int(first.sample_rate),
                first.width,
                subtype=subtype,
                format=self.format,
            )
        except Exception:
            stream.close()
            file.cancelWriting()
            raise
        self.file, self.encoder = file, encoder
        return file, encoder

    def update(self, ports: set[str]):
        if self.file is not None and self.path != self.file.fileName():
            self.stop()
        if "sound" not in ports or self.sound is None:
            return
        path = self.path
        if not path:
            raise ValueError("Missing file path.")
        source = Signal.wrap(self.sound, self.sample_rate)
        sample_rate = source.sample_rate
        if not float(sample_rate).is_integer():
            raise ValueError("Sample rate must be a positive whole number.")
        samples = source.samples
        if not np.isfinite(samples).all():
            raise ValueError("Audio samples must be finite real numbers.")
        if not len(samples):
            return
        if self.file is None or self.encoder is None:
            file, encoder = self.open_recording(path, source)
        else:
            file, encoder = self.file, self.encoder
            if (self.format, sample_rate, source.width) != (encoder.format, encoder.samplerate, encoder.channels):
                raise ValueError("Choose a new path for a different format, sample rate, or channel count.")
        try:
            encoder.write(np.clip(samples, -1, 1))
        except Exception:
            self.file = self.encoder = None
            file.cancelWriting()
            encoder.close()
            raise

    def stop(self):
        file, self.file = self.file, None
        encoder, self.encoder = self.encoder, None
        if encoder is not None:
            encoder.close()
        if file is not None and not file.commit():
            raise OSError(file.errorString())


class SaveImage(ld.Node):
    """Saves each incoming image to the chosen path, replacing the previous image.

    A worker thread writes the images. A pause waits until each file holds the latest image
    that its path received.
    """

    KIND = "labdag.save_image"
    image = ld.In(ImageType)
    path = ld.In(ld.Path)
    format = ld.In(ld.Text, "PNG", choices=("PNG", "JPEG", "BMP"), is_required=True)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.saves = SaveQueue(self)

    def update(self, ports: set[str]):
        if "image" not in ports or self.image is None:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        # The worker thread takes its own copy of the image. The copy shares the pixels.
        self.saves.add(self.path, partial(self.write, QImage(self.image), self.path, self.format))

    @staticmethod
    def write(image: QImage, path: str, file_format: str):
        with replacement(path) as file:
            writer = QImageWriter(file, file_format.encode("ascii"))
            if not writer.write(image):
                raise OSError(writer.errorString())

    def stop(self):
        self.saves.finish()


class SaveVideo(ld.Node):
    """Records incoming images, or the new frames of an image buffer, to one MP4 file.

    Images play at fps. A buffer plays at its own frame rate. A pause, disconnect, or path
    change finishes the recording. A recording replaces an existing file only while overwrite
    is on. Turning overwrite on restarts the recording with every frame the input holds.
    H.264 plays in most players. MPEG-4 also takes small frames and high frame rates.
    """

    KIND = "labdag.save_video"
    frames = ld.In(ImageType | ImageBufferType)
    path = ld.In(ld.Path)
    codec = ld.In(ld.Text, "H.264", choices=("H.264", "MPEG-4"), is_required=True)
    fps = ld.In(ld.Number, 30, is_required=True)
    overwrite = ld.In(ld.Bool, default=False)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.last_frame = None
        self.recording = None

    def find_hidden_ports(self) -> set[str]:
        return {"fps"} if self.graph.resolve_input_type(self, "frames") == ImageBufferType else set()

    def update(self, ports: set[str]):
        clip = self.frames
        if self.recording and (self.recording.path != self.path or clip is None):
            self.stop()
        should_restart = self.overwrite and "overwrite" in ports
        if clip is None or ("frames" not in ports and not should_restart):
            return
        if isinstance(clip, ImageBuffer):
            fps, frames = clip.fps, clip.frames
            if not should_restart:
                frames = frames[clip.find_frame(self.last_frame) + 1 :]
        else:
            fps, frames = self.fps, (clip.copy(),)
        if should_restart:
            if not frames:
                raise ValueError("The image buffer is empty.")
            self.stop()
        if not frames:
            return
        if self.recording is None:
            # The first frames supply the size and rate of the recording.
            if not self.path:
                raise ValueError("Missing file path.")
            if not self.overwrite and pathlib.Path(self.path).exists():
                raise ValueError("The file exists. Turn on overwrite to replace it.")
            self.recording = Mp4Recording(self.path, self.codec, fps, frames, self.report)
        elif (self.codec, fps) != (self.recording.codec, self.recording.fps):
            raise ValueError("Turn on overwrite or choose a new path to change the codec or frame rate.")
        else:
            for image in frames:
                self.recording.send(image)
        self.last_frame = frames[-1]

    def stop(self):
        if self.recording is not None:
            recording, self.recording = self.recording, None
            recording.close()


class SaveRaw(ld.Node):
    """Appends each incoming value as an independent binary pickle record at the chosen path."""

    KIND = "labdag.save_raw"
    value = ld.In(ld.Any)
    path = ld.In(ld.Path)

    def update(self, ports: set[str]):
        if "value" not in ports:
            return
        if not self.path:
            raise ValueError("Missing file path.")
        record = pickle.dumps(self.value, protocol=pickle.HIGHEST_PROTOCOL)
        with pathlib.Path(self.path).open("ab", buffering=0) as file:
            start = file.tell()
            try:
                written = file.write(record)
            except OSError:
                file.truncate(start)
                raise
            if written != len(record):
                file.truncate(start)
                raise OSError("Incomplete raw record.")
