from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtGui import QImage

from labdag.graph import Graph
from labdag.media.images import Image, read_pixels
from labdag.node import Node
from labdag.plugins.default.functions import Convert
from labdag.plugins.default.functions import graphics as tools


def transform(cls: type[Node], **inputs: object) -> Image:
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(cls)
    for port, value in inputs.items():
        graph.send(node, port, value)
    graph.play()
    graph.flush()
    assert errors == []
    image = node.sent["out"]
    assert isinstance(image, Image)
    return image


def test_convert_round_trips_pixels_and_handles_row_padding():
    graph = Graph()
    source, sink = graph.add(Convert), graph.add(Convert)
    graph.connect(source, "out", sink, "value")
    source.to, sink.to = "Image", "Array"
    original = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)[:, ::-1]
    source.value = original
    graph.play()
    graph.flush()
    image, rgba = source.sent["out"], sink.sent["out"]
    assert isinstance(image, Image)
    assert isinstance(rgba, np.ndarray)
    assert image.width() == 5
    assert image.height() == 3
    np.testing.assert_array_equal(rgba[..., :3], original)
    assert np.all(rgba[..., 3] == 255)
    original[:] = 0
    rgba[:] = 0
    assert image.pixelColor(0, 0).getRgb() == (12, 13, 14, 255)


def test_image_grayscale_array_conversion_clips_and_rounds_floats():
    image = transform(Convert, to="Image", value=np.array([[-4, 300.1, 16.7]]))
    assert image.format() == QImage.Format.Format_Grayscale8
    assert [image.pixelColor(x, 0).red() for x in range(3)] == [0, 255, 17]


def test_bgr_round_trip_preserves_colors_across_padded_rows():
    rgb = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    bgr = read_pixels(Image.from_array(rgb), is_bgr=True)
    np.testing.assert_array_equal(bgr, rgb[..., ::-1])
    assert bgr.flags.c_contiguous
    annotated = Image.from_array(bgr, is_bgr=True)
    bgr[:] = 0
    np.testing.assert_array_equal(read_pixels(annotated)[..., :3], rgb)
    np.testing.assert_array_equal(read_pixels(annotated, is_bgr=True), rgb[..., ::-1])


@pytest.mark.parametrize(
    ("node", "inputs", "expected"),
    [
        (tools.Flip, {"axis": "Horizontal"}, [[60, 40, 20], [120, 100, 80]]),
        (tools.Rotate, {"degrees": 90}, [[80, 20], [100, 40], [120, 60]]),
        (tools.Invert, {}, [[235, 215, 195], [175, 155, 135]]),
    ],
)
def test_pixel_transforms_return_new_pixels_and_keep_the_source(node: type[Node], inputs: dict, expected: list):
    gray = np.array([[20, 40, 60], [80, 100, 120]], np.uint8)
    source = transform(Convert, to="Image", value=gray)
    image = transform(node, value=source, **inputs)
    np.testing.assert_array_equal(read_pixels(image)[..., 0], expected)
    assert source.pixelColor(0, 0).red() == 20


def test_resize_scales_full_image_to_exact_dimensions():
    rgba = np.array([[[255, 0, 0, 255], [0, 0, 255, 128]]], np.uint8)
    source = Image.from_array(rgba)
    resized = transform(tools.Resize, value=source, width=4.0, height=3.0)
    assert isinstance(resized, Image)
    assert (resized.width(), resized.height()) == (4, 3)
    assert resized.pixelColor(0, 0).getRgb() == (255, 0, 0, 255)
    assert resized.pixelColor(3, 2).getRgb() == (0, 0, 255, 128)
    np.testing.assert_array_equal(read_pixels(source), rgba)


@pytest.mark.parametrize(("port", "value"), [("width", 0), ("height", 1.5), ("width", np.inf)])
def test_resize_reports_invalid_dimensions_and_recovers(port: str, value: float):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(tools.Resize)
    node.value = Image.from_array(np.zeros((3, 4), dtype=np.uint8))
    node.width, node.height = 2, 1
    graph.send(node, port, value)
    graph.play()
    graph.flush()
    assert errors == ["Resize: Width and height must be positive whole numbers."]
    assert "out" not in node.sent
    graph.send(node, port, 2)
    graph.flush()
    resized = node.sent["out"]
    assert isinstance(resized, Image)
    assert (resized.width(), resized.height()) == (node.width, node.height)


def test_grayscale_preserves_alpha():
    rgba = np.tile(np.array([200, 40, 20, 120], np.uint8), (3, 6, 1))
    image = transform(Convert, to="Image", value=rgba)
    grayscale = transform(tools.Grayscale, value=image)
    assert grayscale.pixelColor(0, 0).getRgb() == (86, 86, 86, 120)


@pytest.mark.parametrize("bad", [np.empty((0, 2)), np.zeros((1, 4, 2)), np.array([[np.nan]])])
def test_array_to_image_reports_bad_pixels_and_recovers(bad: np.ndarray):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(Convert)
    node.to = "Image"
    graph.play()
    node.value = bad
    graph.flush()
    assert len(errors) == 1
    assert "out" not in node.sent
    node.value = np.array([[42]])
    graph.flush()
    image = node.sent["out"]
    assert isinstance(image, Image)
    assert image.pixelColor(0, 0).red() == 42
