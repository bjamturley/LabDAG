from __future__ import annotations

import pathlib

import numpy as np
import pytest
from PyQt6.QtGui import QColor

import labdag as ld
from labdag.geometry import Box, Ellipse, Line, Point, Shape
from labdag.graph import Graph
from labdag.media.images import Image, ImageType, read_pixels
from labdag.media.video import ImageBuffer, Video, VideoType
from labdag.plugins.default import media
from labdag.plugins.default.functions import graphics


def sent_frame(node: ld.Node) -> Image:
    """Returns the frame of the video that the node sends on out."""
    clip = node.sent["out"]
    assert isinstance(clip, Video)
    frame = clip.image
    assert frame is not None
    return frame


def test_crop_clips_a_box_to_the_frame_and_clears_an_empty_crop():
    graph = Graph()
    node = graph.add(graphics.Crop)
    frame = Image.from_array(np.arange(60, dtype=np.uint8).reshape(3, 5, 4))
    graph.play()
    node.value = frame
    graph.flush()
    passed = node.sent["out"]
    assert passed is frame
    node.box = Box((Point(3.2, 1), Point(-2, 3.5)))
    graph.flush()
    cropped = node.sent["out"]
    assert isinstance(cropped, Image)
    np.testing.assert_array_equal(read_pixels(cropped), read_pixels(frame)[1:, :4])
    node.value = Video(None, frame, 1.5)
    node.box = Box((Point(5, 1), Point(7, 3)))
    graph.flush()
    cleared = node.sent["out"]
    assert cleared is None
    node.box = Box((Point(4, 2), Point(5, 3)))
    graph.flush()
    clip = node.sent["out"]
    assert isinstance(clip, Video)
    assert clip.position == 1.5
    np.testing.assert_array_equal(read_pixels(sent_frame(node)), read_pixels(frame)[2:, 4:])
    graph.pause()


def test_difference_compares_rgb_to_a_reference_and_keeps_video_position(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(graphics.Difference)
    original = np.array([[[0, 200, 40, 128], [255, 3, 16, 255]]], np.uint8)
    frame = Image.from_array(original)
    reference = Image.from_array(np.array([[[255, 3, 40, 255], [255, 3, 16, 0]]], np.uint8))
    path = tmp_path / "reference.png"
    assert reference.save(str(path))
    graph.set_file(node, "reference", str(path))
    node.value = frame
    graph.play()
    graph.flush()
    expected = [[[255, 197, 0, 128], [0, 0, 0, 255]]]
    difference = node.sent["out"]
    assert isinstance(difference, Image)
    np.testing.assert_array_equal(read_pixels(difference), expected)
    np.testing.assert_array_equal(read_pixels(frame), original)
    node.value = Video(tmp_path / "clip.mp4", frame, 2.5)
    node.reference = None
    graph.flush()
    cleared = node.sent["out"]
    assert cleared is None
    node.reference = Image.from_array(np.zeros((2, 1), np.uint8))
    graph.flush()
    assert errors == ["Difference: The frame and reference must have the same dimensions."]
    node.reference = reference
    graph.flush()
    clip = node.sent["out"]
    assert isinstance(clip, Video)
    difference = clip.image
    assert difference is not None
    assert isinstance(node.value, Video)
    assert (clip.path, clip.position) == (node.value.path, 2.5)
    np.testing.assert_array_equal(read_pixels(difference), expected)
    graph.pause()


@pytest.mark.usefixtures("app")
def test_dimensions_follow_the_current_frame():
    graph = Graph()
    node = graph.add(graphics.Dimensions)
    image = Image.from_array(np.zeros((3, 7), np.uint8))
    frame = Image.from_array(np.zeros((8, 2), np.uint8))
    graph.play()
    try:
        for value, size in (
            (image, (7, 3)),
            (Video(None, frame, 1.5), (2, 8)),
            (ImageBuffer((image,), 10), (7, 3)),
            (None, (None, None)),
        ):
            node.value = value
            graph.flush()
            assert (node.sent["width"], node.sent["height"]) == size
    finally:
        graph.pause()


@pytest.mark.usefixtures("app")
def test_mask_and_overlay_switch_between_a_still_file_and_buffer_playback(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    mask, overlay, invert, buffer = (
        graph.add(graphics.Mask),
        graph.add(graphics.Overlay),
        graph.add(graphics.Invert),
        graph.add(media.ImageBuffer),
    )
    graph.connect(mask, "out", overlay, "value")
    graph.connect(overlay, "out", invert, "value")
    still = Image.from_array(np.full((24, 32, 4), [60, 80, 100, 128], np.uint8))
    path = tmp_path / "still.png"
    assert still.save(str(path))
    graph.set_file(mask, "value", str(path))
    assert all(graph.resolve(node, "out") == ImageType for node in (mask, overlay, invert))
    image_sink = graph.add(media.Image)
    graph.connect(invert, "out", image_sink, "value")

    mask.shape = Box((Point(4, 4), Point(24, 20)))
    overlay.shapes[0].shape = Point(8, 8)
    graph.play()
    try:
        graph.flush()
        annotated = overlay.sent["out"]
        assert isinstance(annotated, Image)
        assert annotated.pixelColor(0, 0).alpha() == 0
        assert annotated.pixelColor(8, 8) != still.pixelColor(8, 8)
        assert annotated.pixelColor(16, 12) == still.pixelColor(16, 12)
        inverted = image_sink.sent["out"]
        assert isinstance(inverted, Image)
        assert inverted.pixelColor(16, 12).getRgb() == (195, 175, 155, 128)
        preview = invert.make_figure()
        invert.draw(preview)
        assert preview.image == inverted
        assert mask.find_hidden_ports() == {"loop"}

        graph.connect(buffer, "out", mask, "value")
        assert all(graph.resolve(node, "out") == VideoType for node in (mask, overlay, invert))
        assert graph.resolve(image_sink, "value") == ImageType
        buffer.image = still
        graph.flush()
        clip = invert.sent["out"]
        assert isinstance(clip, Video)
        assert clip.position == 0
        assert clip.image == inverted
        assert image_sink.value is clip.image
        assert mask.find_hidden_ports() == set()
        assert overlay.find_hidden_ports() == {"loop"}
        graph.disconnect(buffer, "out", mask, "value")
        graph.flush()
        assert isinstance(invert.sent["out"], Image)
        assert invert.sent["out"] == inverted
        assert graph.resolve(invert, "out") == ImageType
        assert not errors
    finally:
        graph.pause()


def test_dynamic_graphics_wire_carries_the_output_type_for_each_value():
    class Source(ld.Node):
        out = ld.Out(ld.Any)

    errors = []
    graph = Graph(failed=errors.append)
    source, invert, sink = graph.add(Source), graph.add(graphics.Invert), graph.add(media.Image)
    preview = graph.add(media.Image)
    graph.connect(source, "out", preview, "value")
    graph.connect(source, "out", invert, "value")
    graph.connect(invert, "out", sink, "value")
    graph.play()
    image = Image.from_array(np.array([[10]], np.uint8))
    source.out = Video(None, image, 2.5)
    graph.flush()
    clip = invert.sent["out"]
    assert isinstance(clip, Video)
    shown = preview.value
    assert shown is image
    assert clip.position == 2.5
    assert invert.sent_types["out"] == VideoType
    assert sink.value is clip.image
    assert graph.resolve_input_type(sink, "value") == ImageType
    source.out = image
    graph.flush()
    assert invert.sent_types["out"] == ImageType
    inverted = sink.value
    assert inverted is not None
    assert inverted.pixelColor(0, 0).red() == 245
    source.out = None
    graph.flush()
    assert preview.value is None
    assert sink.value is None
    assert not errors
    graph.pause()


def test_video_transforms_chain_and_reapply_to_the_source_frame(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    resize, rotate, flip, gray = (
        graph.add(graphics.Resize),
        graph.add(graphics.Rotate),
        graph.add(graphics.Flip),
        graph.add(graphics.Grayscale),
    )
    for source, target in ((resize, rotate), (rotate, flip), (flip, gray)):
        graph.connect(source, "out", target, "value")
    resize.width, resize.height = 2, 3
    graph.play()
    path = tmp_path / "clip.mp4"
    for second, rgb in enumerate(((255, 0, 0), (0, 255, 0)), start=1):
        image = Image.from_array(np.array([[rgb, (0, 0, 255)]], np.uint8))
        resize.value = Video(path, image, second / 4)
        graph.flush()
        clip = gray.sent["out"]
        assert isinstance(clip, Video)
        frame = clip.image
        assert frame is not None
        assert (clip.path, clip.position) == (path, second / 4)
        luma = 76 if second == 1 else 150
        np.testing.assert_array_equal(read_pixels(frame)[..., 0], [[luma] * 3, [29] * 3])
        assert image.pixelColor(0, 0).getRgb() == (*rgb, 255)
    flip.axis = "Vertical"
    graph.flush()
    np.testing.assert_array_equal(read_pixels(sent_frame(gray))[..., 0], [[29] * 3, [150] * 3])
    resize.width = 0
    graph.flush()
    assert errors == ["Resize: Width and height must be positive whole numbers."]
    resize.width = 1
    graph.flush()
    assert sent_frame(gray).height() == 1
    graph.disconnect(resize, "out", rotate, "value")
    graph.flush()
    assert all(node.sent["out"] is None for node in (rotate, flip, gray))
    graph.pause()


@pytest.mark.parametrize(
    ("shape", "inside", "outside"),
    [
        (Box((Point(2, 2), Point(10, 10))), (2, 2), (10, 10)),
        (Ellipse((Point(2, 2), Point(10, 10))), (6, 6), (2, 2)),
        (Line((Point(2, 6), Point(10, 6))), (6, 6), (6, 8)),
        (Line((Point(2, 2), Point(10, 2), Point(10, 10))), (10, 6), (6, 6)),
        (Point(7, 8), (7, 8), (8, 8)),
        (
            Shape.from_list(
                [
                    [(-3, -3), (12, -3), (12, 12), (-3, 12)],
                    [(4, 4), (8, 4), (8, 8), (4, 8)],
                ]
            ),
            (0, 0),
            (5, 5),
        ),
    ],
)
@pytest.mark.usefixtures("app")
def test_mask_invert_swaps_inside_and_outside_on_a_buffer(shape: Point | Shape, inside: tuple, outside: tuple):
    errors = []
    graph = Graph(failed=errors.append)
    mask = graph.add(graphics.Mask)
    original = np.full((12, 12, 4), [40, 80, 120, 135], np.uint8)
    image = Image.from_array(original)
    mask.value = ImageBuffer((image,), 10)
    mask.shape = shape
    graph.play()
    try:
        graph.flush()
        output = sent_frame(mask)
        assert output.pixelColor(*inside) == image.pixelColor(*inside)
        assert output.pixelColor(*outside).alpha() == 0
        mask.invert = True
        graph.flush()
        inverted = sent_frame(mask)
        assert inverted.pixelColor(*outside) == image.pixelColor(*outside)
        np.testing.assert_array_equal(read_pixels(output)[..., 3] + read_pixels(inverted)[..., 3], 135)
        mask.invert, mask.shape = False, Shape(())
        graph.flush()
        assert not read_pixels(sent_frame(mask))[..., 3].any()
        mask.shape = None
        graph.flush()
        assert sent_frame(mask) == image
        np.testing.assert_array_equal(read_pixels(image), original)
        assert not errors
    finally:
        graph.pause()


@pytest.mark.usefixtures("app")
def test_overlay_draws_shapes_and_tracks_each_rows_color_and_label():
    errors = []
    graph = Graph(failed=errors.append)
    overlay = graph.add(graphics.Overlay)
    graph.push(overlay, "shapes")
    box, point = overlay.shapes
    box.shape = Box((Point(8, 40), Point(30, 60)))
    point.shape = Point(66, 40)
    image = Image.from_array(np.zeros((70, 100), np.uint8))
    overlay.value = Video(None, image, 3.5)
    graph.play()
    graph.flush()
    unlabelled = sent_frame(overlay)
    box_color, point_color = unlabelled.pixelColor(8, 50), unlabelled.pixelColor(66, 40)
    assert box_color != point_color
    assert QColor("black") not in (box_color, point_color)
    assert unlabelled.pixelColor(20, 50) == QColor("black")
    assert image.pixelColor(8, 50) == QColor("black")
    point.label = "A"
    graph.flush()
    with_label = read_pixels(sent_frame(overlay))
    assert np.any(with_label[:38, 62:] != read_pixels(unlabelled)[:38, 62:])
    point.label = "BB"
    graph.move(overlay, "shapes", 1, 0)
    graph.flush()
    clip = overlay.sent["out"]
    assert isinstance(clip, Video)
    reordered = clip.image
    assert reordered is not None
    assert clip.position == 3.5
    assert reordered.pixelColor(8, 50) == box_color
    assert reordered.pixelColor(66, 40) == point_color
    assert np.any(read_pixels(reordered)[:38, 62:] != with_label[:38, 62:])
    graph.pop(overlay, "shapes", 1)
    graph.flush()
    assert sent_frame(overlay).pixelColor(66, 40) == QColor("black")
    graph.pop(overlay, "shapes", 0)
    graph.flush()
    assert sent_frame(overlay) == image
    assert not errors
    graph.pause()
