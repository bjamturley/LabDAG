"""Nodes for images, image buffers, and video."""

import labdag as ld
from labdag.media import images, video
from labdag.media.images import ImagePreview, ImageType
from labdag.media.video import (
    GraphicsNode,
    ImageBufferType,
    VideoType,
    check_frame_rate,
    is_animated_file,
)

MENU = "objects"


class Image(ImagePreview, ld.Node):
    """Shows and sends the image from its input wire or selected file."""

    KIND = "labdag.image"
    value = ld.In(ImageType, drop_files=("image",))
    out = ld.Out(ImageType, like="value")

    def update(self, _ports: set[str]):
        if self.value is not None or self.sent:
            self.out = self.value


class ImageBuffer(ld.Node):
    """Keeps the latest images in arrival order. Capacity sets the maximum frame count.

    Each image sends a snapshot, even before the buffer fills. FPS sets the playback and
    export rate. A clear trigger empties the buffer.
    """

    KIND = "labdag.image_buffer"
    image = ld.In(ImageType)
    capacity = ld.In(ld.Number, 30, is_required=True)
    fps = ld.In(ld.Number, 30, is_required=True)
    clear = ld.In(ld.Trigger)
    out = ld.Out(ImageBufferType)

    def update(self, ports: set[str]):
        if not float(self.capacity).is_integer() or self.capacity < 1:
            raise ValueError("Capacity must be a positive whole number.")
        check_frame_rate(self.fps)
        previous = self.out
        frames = previous.frames if previous is not None and "clear" not in ports else ()
        if "image" in ports and self.image is not None:
            if self.image.isNull():
                raise ValueError("The image is empty.")
            frames = (*frames, images.Image(self.image.copy()))
        if frames or "clear" in ports:
            self.out = video.ImageBuffer(frames[-int(self.capacity) :], self.fps)


class Video(GraphicsNode):
    """Plays a file or an image buffer, or shows the current frame from another Video.

    Image inputs receive each frame. Video inputs receive the clip with its playback position.
    """

    KIND = "labdag.video"
    value = ld.In(VideoType, drop_files=("video", is_animated_file))
    out = ld.Out(VideoType, like="value")
