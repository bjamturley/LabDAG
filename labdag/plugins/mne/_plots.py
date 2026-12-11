"""The base of the nodes that show MNE's plot of their value."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from functools import partial
from queue import SimpleQueue
from typing import Generic, TypeVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import labdag as ld
import mne
from labdag.media.images import Image, ImageView

# The MNE value that a node plots.
PlottedT = TypeVar("PlottedT", bound=mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked | mne.time_frequency.Spectrum)

# The thread that draws a plot holds this lock, as all threads share the one state of pyplot.
PYPLOT = threading.Lock()
# The plots that the figures wait for.
PLOTS: SimpleQueue[Callable[[], None]] = SimpleQueue()
# The width in inches of a plot that stretches to the shape of its widget.
STRETCHED_WIDTH = 4.8


def draw_plots():
    while True:
        try:
            PLOTS.get()()
        except Exception:
            logging.getLogger(__name__).exception("MNE plot worker failed")


threading.Thread(target=draw_plots, daemon=True, name="MNE plots").start()


def render_image(plot: Callable[[], Figure], shape: tuple[int, int] | None = None) -> Image:
    """Renders the matplotlib figure that `plot()` draws as an image, and closes the figure.

    Given the width and the height of the widget that shows the image, stretches the figure
    to that shape.
    """
    with PYPLOT:
        figure = plot()
        try:
            if shape is not None:
                figure.set_size_inches(STRETCHED_WIDTH, STRETCHED_WIDTH * shape[1] / shape[0])
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            return Image.from_array(np.asarray(canvas.buffer_rgba()))
        finally:
            plt.close(figure)


class Plot(ld.Node[ImageView], Generic[PlottedT]):
    """Shows MNE's plot of the value on `out`.

    A worker thread draws the plot, and the figure keeps its plot until the next one is ready.
    """

    out: ld.Out[PlottedT]

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        # The value and the shape of the plot that the figure asked for last.
        self.asked: tuple[PlottedT, tuple[int, int]] | None = None
        # The newest plot.
        self.image: Image | None = None
        self.is_rendering = False
        self.plot_error: str | None = None

    def make_figure(self) -> ImageView:
        return ImageView()

    def read_plotted_value(self) -> PlottedT | None:
        """Returns the value that the figure shows."""
        return self.out

    def plot(self, value: PlottedT) -> Figure:
        if isinstance(value, mne.Evoked):
            return value.plot(show=False)
        return value.plot(show=False, show_scrollbars=False)

    def draw(self, figure: ImageView, /):
        value, shape = self.read_plotted_value(), (figure.width(), figure.height())
        if value is None:
            self.asked = self.image = self.plot_error = None
        elif self.asked is None or self.asked[0] is not value or self.asked[1] != shape:
            self.asked = value, shape
            if not self.is_rendering:
                self.is_rendering = True
                PLOTS.put(self.render)
        figure.set_image(self.image)
        if self.plot_error is not None:
            raise ValueError(self.plot_error)

    def render(self):
        """Takes the newest request when the worker reaches this node."""
        if self.graph.is_closed:
            return
        request = self.asked
        image = message = None
        try:
            if request is not None:
                image = render_image(partial(self.plot, request[0]), request[1])
        except Exception as error:  # noqa: BLE001 - Report backend failures to the graph thread.
            message = str(error) or type(error).__name__
        self.graph.queue(partial(self.show, request, image, message), self)

    def show(self, request: tuple[PlottedT, tuple[int, int]] | None, image: Image | None, message: str | None):
        if request is self.asked:
            self.plot_error = message
            if message is None:
                self.image = image
        elif self.asked is not None:
            PLOTS.put(self.render)
            return
        self.is_rendering = False
        self.graph.updated(self)
