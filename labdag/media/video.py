"""Buffered images, video playback, and frame processing."""

from __future__ import annotations

import math
import pathlib
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import chain
from operator import attrgetter
from queue import Full, Queue
from typing import TYPE_CHECKING, ClassVar

from PyQt6.QtCore import (
    QCoreApplication,
    QEventLoop,
    QMimeDatabase,
    Qt,
    QTimer,
    QUrl,
)
from PyQt6.QtGui import QImage, QImageReader

import labdag as ld
from labdag.files import replacement
from labdag.media.images import IMAGE_PATTERNS, Image, ImageType, ImageView, make_image_preview

if TYPE_CHECKING:
    from PyQt6.QtMultimedia import QMediaPlayer, QVideoFrame, QVideoSink

MILLISECONDS_PER_SECOND = 1000
# QVideoFrame counts its start and end times in microseconds.
MICROSECONDS_PER_SECOND = 1_000_000
# QTimer holds its interval in milliseconds as a signed 32-bit int.
MAX_TIMER_INTERVAL_MS = 2**31 - 1
# The producer waits for the encoder once this many additional frames fill the queue.
MP4_QUEUE_FRAMES = 4
# A full queue wakes the producer at this interval to check whether the encoder exited.
MP4_QUEUE_WAIT_SECONDS = 0.05


@dataclass(frozen=True, eq=False)
class ImageBuffer:
    """Holds a snapshot of the retained frames from oldest to newest and the frame rate that plays them."""

    frames: tuple[Image, ...]
    fps: float
    wire_type: ClassVar[ld.DataType[ImageBuffer]]

    def __str__(self) -> str:
        return f"{len(self.frames)} frames at {self.fps:g} fps"

    def find_frame(self, frame: QImage | None) -> int:
        """Returns the index of the newest frame that is `frame` itself, or -1.

        Overlapping snapshots share frame objects.
        """
        return next((i for i in reversed(range(len(self.frames))) if self.frames[i] is frame), -1)


ImageBufferType = ImageBuffer.wire_type = ld.register_type(ld.DataType("ImageBuffer", color="#ad7497"))
ld.register_converter(ld.List, lambda buffer: list(buffer.frames), sources=(ImageBufferType,))


def check_frame_rate(fps: float) -> None:
    """Raises ValueError for a frame rate whose playback interval a Qt timer cannot keep."""
    if not 0 < fps <= MILLISECONDS_PER_SECOND or MILLISECONDS_PER_SECOND / fps > MAX_TIMER_INTERVAL_MS:
        raise ValueError("Frame rate must give a playback interval of 1 ms to 24.85 days.")


class Mp4Recording:
    """Encodes a stream of images to MP4 on a worker thread."""

    def __init__(self, path: str, codec: str, fps: float, frames: Sequence[QImage], failed: Callable[[str], None]):
        if not 0 < fps < math.inf:
            raise ValueError("Frame rate must be positive and finite.")
        self.path = path
        self.codec = codec
        self.fps = fps
        self.size = frames[0].size()
        if self.size.isEmpty() or any(image.size() != self.size for image in frames):
            raise ValueError("All frames in a video must have the same dimensions and contain pixels.")
        self.incoming: Queue[QImage | None] = Queue(maxsize=MP4_QUEUE_FRAMES)
        images = chain(iter(frames), iter(self.incoming.get, None))
        self.thread = threading.Thread(target=self.run, args=(images, failed))
        self.thread.start()

    def send(self, image: QImage | None):
        if image is not None and image.size() != self.size:
            raise ValueError("All frames in a video must have the same dimensions.")
        while self.thread.is_alive():
            try:
                self.incoming.put(image, timeout=MP4_QUEUE_WAIT_SECONDS)
            except Full:
                continue
            return

    def close(self):
        self.send(None)
        self.thread.join()

    def run(self, images: Iterator[QImage | None], failed: Callable[[str], None]):
        try:
            self.encode(images)
        except Exception as error:  # noqa: BLE001 - Report encoder failures to the graph thread.
            failed(str(error))

    def encode(self, images: Iterator[QImage | None]):
        from PyQt6.QtMultimedia import (
            QMediaCaptureSession,
            QMediaFormat,
            QMediaRecorder,
            QVideoFrame,
            QVideoFrameInput,
        )

        if QCoreApplication.instance() is None:
            raise RuntimeError("Video export requires a Qt application.")
        session = QMediaCaptureSession()
        source = QVideoFrameInput(session)
        recorder = QMediaRecorder(session)
        session.setVideoFrameInput(source)
        session.setRecorder(recorder)
        media_format = QMediaFormat(QMediaFormat.FileFormat.MPEG4)
        codecs = {"H.264": QMediaFormat.VideoCodec.H264, "MPEG-4": QMediaFormat.VideoCodec.MPEG4}
        media_format.setVideoCodec(codecs[self.codec])
        if not media_format.isSupported(QMediaFormat.ConversionMode.Encode):
            raise ValueError(f"Qt Multimedia has no {self.codec} encoder.")
        recorder.setMediaFormat(media_format)
        recorder.setAutoStop(True)

        with replacement(self.path) as file:
            recorder.setOutputDevice(file)
            index = 0
            pending = None
            has_ended = False

            def send_frame():
                nonlocal index, pending, has_ended
                if has_ended:
                    return
                if pending is None:
                    image = next(images, None)
                    pending = QVideoFrame() if image is None else QVideoFrame(image)
                    if image is not None:
                        pending.setStreamFrameRate(self.fps)
                        pending.setStartTime(round(index * MICROSECONDS_PER_SECOND / self.fps))
                        pending.setEndTime(round((index + 1) * MICROSECONDS_PER_SECOND / self.fps))
                if source.sendVideoFrame(pending):
                    has_ended = not pending.isValid()
                    pending = None
                    index += 1

            source.readyToSendVideoFrame.connect(send_frame)
            events = QEventLoop()
            recorder.record()
            while recorder.recorderState() != QMediaRecorder.RecorderState.StoppedState:
                events.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents)
            source.readyToSendVideoFrame.disconnect(send_frame)
            if recorder.error() != QMediaRecorder.Error.NoError:
                size = f"{self.size.width()}x{self.size.height()}"
                raise OSError(
                    f"{self.codec} encoding of {size} frames at {self.fps:g} fps failed: {recorder.errorString()}"
                )
            if not has_ended:
                raise OSError("The encoder stopped before the end of the video.")


@dataclass(frozen=True)
class Video:
    path: pathlib.Path | None
    image: Image | None = None
    position: float = 0.0
    wire_type: ClassVar[ld.DataType[Video]]

    @classmethod
    def read(cls, path: str) -> Video:
        source = pathlib.Path(path).resolve(strict=True)
        with source.open("rb") as file:
            if not file.read(1):
                raise ValueError("The video file is empty.")
        return cls(source)

    def __str__(self) -> str:
        name = self.path.name if self.path is not None else "Buffered video"
        return f"{name} at {self.position:g} s"


def read_still(clip: Video | ImageBuffer | QImage | None) -> QImage | None:
    """Returns the current frame of a video, the newest frame of an image buffer, or the image."""
    if isinstance(clip, ImageBuffer):
        return clip.frames[-1] if clip.frames else None
    return clip.image if isinstance(clip, Video) else clip


def make_frame_preview() -> tuple[ImageView, Callable[[Video | ImageBuffer | QImage | None], None]]:
    """Builds a view of the current frame of a video or the newest frame of an image buffer."""
    view, show = make_image_preview()
    return view, lambda clip: show(read_still(clip))


VIDEO_PATTERNS = "*.mp4 *.mov *.mkv *.webm *.avi *.m4v *.mpeg *.mpg *.gif"

VideoType = Video.wire_type = ld.register_type(
    ld.DataType(
        "Video",
        color="#9767a8",
        takes=(ImageBufferType,),
        load_file=Video.read,
        file_filter=f"Video files ({VIDEO_PATTERNS});;All files (*)",
    )
)
ld.register_cast(VideoType, ImageType, attrgetter("image"))


def to_image(clip: Video) -> Image:
    if clip.image is None:
        raise ValueError("Play the video to convert its current frame.")
    return clip.image


ld.register_converter(ImageType, to_image, sources=(VideoType,))


def is_animated(reader: QImageReader) -> bool:
    return reader.supportsAnimation() and reader.imageCount() != 1


def is_animated_file(path: pathlib.Path) -> bool:
    """Returns whether a file holds an image of several frames."""
    return is_animated(QImageReader(str(path)))


def read_graphics(path: str) -> Video | Image:
    """Loads a still image, or opens a video or an animated image file."""
    reader = QImageReader(path)
    if is_animated(reader):
        return Video.read(path)
    if reader.canRead() or QMimeDatabase().mimeTypeForFile(path).name().startswith("image/"):
        return Image.read(path)
    return Video.read(path)


GraphicsType = replace(
    ImageType | VideoType,
    load_file=read_graphics,
    file_filter=f"Images and videos ({IMAGE_PATTERNS} {VIDEO_PATTERNS});;All files (*)",
)


class GraphicsOutput(ld.Out):
    def resolve_carried_type(self, source: ld.DataType, value: object) -> ld.DataType:
        if isinstance(value, QImage) or source == ImageType:
            return ImageType
        if isinstance(value, (Video, ImageBuffer)) or source in (VideoType, ImageBufferType):
            return VideoType
        return ld.Any


class GraphicsNode(ld.Node[ImageView]):
    """Transforms still images and the current frame of a video or image buffer."""

    value = ld.In(GraphicsType)
    loop = ld.In(ld.Bool)
    out = GraphicsOutput(ld.Any, like="value")
    transform = None

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        # The newest frame of the player and its position in seconds. The next update consumes it.
        self.arrived: tuple[QVideoFrame, float] | None = None
        self.current_frame: Video | QImage | None = None
        # The index of the buffer frame on screen, or -1 before the first frame.
        self.frame_index = -1
        self.player: QMediaPlayer | None = None
        # The sink that hands the player's frames to the node.
        self.sink: QVideoSink | None = None
        # The clip that the player plays.
        self.video: Video | None = None
        # The buffer that the timer plays.
        self.buffer: ImageBuffer | None = None
        self.timer: QTimer | None = None

    def make_figure(self) -> ImageView:
        return ImageView()

    def find_hidden_ports(self) -> set[str]:
        clip = self.value
        if clip is not None:
            if isinstance(clip, QImage) or (isinstance(clip, Video) and clip.image is not None):
                return {"loop"}
            return set()
        if self.is_wired("value") and self.graph.resolve_input_type(self, "value") in (
            ImageType,
            VideoType,
        ):
            return {"loop"}
        return set()

    def start(self):
        self.touch()

    def update(self, ports: set[str]):
        previous = self.current_frame
        self.update_playback(ports)
        clip = self.current_frame
        # A wire can send the same frame twice, or send a clear for an empty buffer.
        is_delivered = "value" in ports and self.player is None and self.timer is None
        is_new_frame = clip is not previous or is_delivered
        if clip is None or self.transform is None:
            if is_new_frame:
                self.out = clip
        elif is_new_frame or not ports or ports - {"value", "loop", "tick", "frame"}:
            if isinstance(clip, Video):
                image = self.transform(clip.image)
                self.out = replace(clip, image=image) if image is not None else None
            else:
                self.out = self.transform(clip)

    def update_playback(self, ports: set[str]):
        clip = self.value
        if isinstance(clip, ImageBuffer):
            if clip.frames:
                self.play_buffer(clip, ports)
                return
            clip = None
        if (
            clip is None
            or (isinstance(clip, Video) and clip.image is not None)
            or (isinstance(clip, QImage) and self.inputs["value"].type.can_accept(ImageType))
        ):
            self.stop()
            self.current_frame = clip
            return
        if not isinstance(clip, Video):
            self.stop()
            raise ValueError(f"Expected {self.inputs['value'].type.name} or an image buffer.")  # noqa: TRY004 - Port conversion reports invalid input with ValueError.

        from PyQt6.QtMultimedia import QMediaPlayer, QVideoSink

        loops = QMediaPlayer.Loops.Infinite if self.loop else QMediaPlayer.Loops.Once
        if self.player is not None and self.video is clip:
            if "loop" in ports:
                self.player.setLoops(loops)
            if self.arrived is not None:
                (frame, position), self.arrived = self.arrived, None
                image = frame.toImage()
                if not image.isNull():
                    self.current_frame = Video(clip.path, Image(image), position)
            return
        self.stop()
        self.current_frame = None
        self.video = clip
        self.player = player = QMediaPlayer()
        self.sink = sink = QVideoSink(player)
        player.setVideoSink(sink)
        sink.videoFrameChanged.connect(self.capture)
        player.errorOccurred.connect(self.report_media_error)
        player.setLoops(loops)
        player.setSource(QUrl.fromLocalFile(str(clip.path)))
        player.play()

    def play_buffer(self, clip: ImageBuffer, ports: set[str]):
        previous = self.buffer
        if previous is None:
            self.stop()
            self.frame_index = -1
        elif previous is not clip:
            # Continue from the frame on screen.
            self.frame_index = clip.find_frame(previous.frames[self.frame_index])
        elif "value" in ports:
            self.frame_index = -1
        self.buffer = clip
        timer = self.timer
        if timer is None:
            self.timer = timer = QTimer()
            timer.setTimerType(Qt.TimerType.PreciseTimer)
            timer.timeout.connect(partial(self.touch, "tick"))
        last_index = len(clip.frames) - 1
        should_advance = (
            self.frame_index < 0 or "tick" in ports or (not timer.isActive() and self.frame_index < last_index)
        )
        if should_advance:
            self.frame_index = (self.frame_index + 1) % len(clip.frames)
        position = self.frame_index / clip.fps
        frame = self.current_frame
        if should_advance or not isinstance(frame, Video) or frame.position != position:
            self.current_frame = Video(None, clip.frames[self.frame_index], position)
        if self.frame_index < last_index or self.loop:
            interval = round(MILLISECONDS_PER_SECOND / clip.fps)
            if not timer.isActive() or timer.interval() != interval:
                timer.start(interval)
        else:
            timer.stop()

    def capture(self, frame: QVideoFrame):
        """Keeps the player's newest frame of the current clip and its position in seconds."""
        from PyQt6.QtMultimedia import QVideoFrame

        player = self.player
        if player is not None and self.value is self.video and frame.isValid():
            timestamp = frame.startTime()
            position = (
                timestamp / MICROSECONDS_PER_SECOND if timestamp >= 0 else player.position() / MILLISECONDS_PER_SECOND
            )
            # A frame that arrives before the node updated replaces the one that waits, so
            # the update reads the pixels of the newest frame alone. The copy keeps those
            # pixels after the slot returns.
            self.arrived = QVideoFrame(frame), position
            self.touch("frame")

    def report_media_error(self, _error: object, message: str):
        self.report(message)

    def stop(self):
        if self.timer is not None:
            self.timer.stop()
            self.timer = self.buffer = None
        if self.sink is not None:
            self.sink.videoFrameChanged.disconnect(self.capture)
            self.sink = None
        if self.player is not None:
            player, self.player = self.player, None
            player.errorOccurred.disconnect(self.report_media_error)
            player.stop()
            self.video = self.arrived = None

    def draw(self, figure: ImageView, /):
        figure.set_image(read_still(self.out))
