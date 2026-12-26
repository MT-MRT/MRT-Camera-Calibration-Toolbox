"""3D view of the cameras and targets."""

import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from toolboxClass.miscTools.scene_plot import PERSPECTIVE, ScenePlot
from toolboxClass.miscTools.theme import background_color, highlight_color, text_color
from toolboxClass.miscTools.widgets import ChartCanvas

# largest distance between a click and the center of a target in pixels
CLICK_DISTANCE = 25


class SceneView(QWidget, ScenePlot):
    """Shows cameras, frustums, targets and markers, all lengths are in m."""

    # the user clicked on the target with this index
    clicked = Signal(int)

    def __init__(self, dpi, min_size):
        super().__init__()
        self.figure = Figure(dpi=dpi, figsize=(min_size[0] / dpi, min_size[1] / dpi))
        self.canvas = ChartCanvas(self.figure, *min_size)
        self.use_axes(self.figure.add_axes((0.0, 0.0, 1.0, 1.0), projection="3d"))
        # the right button would change the limits of the axes
        self.axes.mouse_init(rotate_btn=1, zoom_btn=[])
        self.pressed = None
        self.controls = QHBoxLayout()
        self.label = QLabel()
        self.label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(self.controls)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.label)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.set_view(PERSPECTIVE)

    # interaction

    def set_zoom(self, zoom):
        ScenePlot.set_zoom(self, zoom)
        self.canvas.draw_idle()

    def on_scroll(self, event):
        self.set_zoom(self.zoom * 1.2**event.step)

    def on_press(self, event):
        self.pressed = (event.x, event.y) if event.button == 1 else None

    def on_release(self, event):
        """Select a target when the mouse was not moved, otherwise the view was rotated."""
        if self.pressed is None or len(self.centers) == 0:
            return
        moved = np.hypot(event.x - self.pressed[0], event.y - self.pressed[1])
        self.pressed = None
        if moved > 3:
            return
        distances = np.hypot(*(self.screen_positions() - (event.x, event.y)).T)
        if distances.min() <= CLICK_DISTANCE * self.canvas.device_pixel_ratio:
            self.clicked.emit(int(distances.argmin()))

    def screen_positions(self):
        """Return the positions of the centers of the targets in pixels of the canvas."""
        x, y, _ = proj3d.proj_transform(*np.transpose(self.centers), self.axes.get_proj())
        return self.axes.transData.transform(np.column_stack([x, y]))

    # drawing, with the colors of the theme

    def line_color(self):
        return text_color().name()

    def selected_color(self):
        return highlight_color()

    def clear(self, message=""):
        """Remove everything and show a message."""
        elevation, azimuth = self.axes.elev, self.axes.azim
        self.axes.clear()
        self.axes.view_init(elevation, azimuth)
        self.axes.set_axis_off()
        self.figure.set_facecolor(background_color().name())
        self.axes.set_facecolor(background_color().name())
        self.points = []
        self.centers = []
        self.label.setText(message)
        self.canvas.draw_idle()
