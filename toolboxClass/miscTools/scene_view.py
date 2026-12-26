"""3D view of the cameras and targets."""

import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from toolboxClass.miscTools.theme import background_color, highlight_color, text_color
from toolboxClass.miscTools.widgets import ChartCanvas

# colors of both cameras
CAMERA_COLORS = ("#5095c8", "#e08a2c")
# elevation and azimuth of the views, all except the first one are drawn without
# perspective to compare lengths
PERSPECTIVE = (25, -60)
TOP = (90, -90)
SIDE = (0, 0)
CAMERA = (0, -90)
# largest distance between a click and the center of a target in pixels
CLICK_DISTANCE = 25
ZOOM_LIMITS = (0.5, 20)
DEFAULT_ZOOM = 1.3


def to_plot(points):
    """Convert camera coordinates (x right, y down, z forward) to the ones of the plot."""
    points = np.asarray(points, float).reshape(-1, 3)
    return np.column_stack([points[:, 0], points[:, 2], -points[:, 1]])


class SceneView(QWidget):
    """Shows cameras, frustums, targets and markers, all lengths are in m."""

    # the user clicked on the target with this index
    clicked = Signal(int)

    def __init__(self, dpi, min_size):
        super().__init__()
        self.figure = Figure(dpi=dpi, figsize=(min_size[0] / dpi, min_size[1] / dpi))
        self.canvas = ChartCanvas(self.figure, *min_size)
        self.axes = self.figure.add_axes((0.0, 0.0, 1.0, 1.0), projection="3d")
        # the right button would change the limits of the axes
        self.axes.mouse_init(rotate_btn=1, zoom_btn=[])
        self.zoom = DEFAULT_ZOOM
        self.aspect = np.ones(3)
        self.points = []
        self.centers = []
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

    def set_view(self, angles):
        """Look from another direction, shows everything."""
        self.axes.view_init(*angles)
        self.axes.set_proj_type("persp" if angles == PERSPECTIVE else "ortho")
        self.set_zoom(DEFAULT_ZOOM)

    def set_zoom(self, zoom):
        self.zoom = min(max(zoom, ZOOM_LIMITS[0]), ZOOM_LIMITS[1])
        # the type hints of matplotlib only know the 2D version
        self.axes.set_box_aspect(self.aspect, zoom=self.zoom)  # ty: ignore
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

    # drawing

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

    def add_line(self, points, closed=False, **style):
        points = to_plot(points)
        self.points.append(points)
        if closed:
            points = np.vstack([points, points[:1]])
        # the axes are a square inside of the canvas, use all of it
        self.axes.plot(*points.T, clip_on=False, **style)

    def add_polygon(self, points, **style):
        polygon = Poly3DCollection([to_plot(points)], **style)
        self.axes.add_collection3d(polygon)
        polygon.set_clip_on(False)

    def add_text(self, point, text, color, **style):
        x, y, z = to_plot(point)[0]
        self.axes.text(x, y, z, text, color=color, **style)

    def add_camera(self, center, corners, name, color, side="right"):
        """Draw the frustum from the center of a camera to the corners (4, 3)."""
        for corner in corners:
            self.add_line([center, corner], color=color, linewidth=1)
        self.add_line(corners, closed=True, color=color, linewidth=1)
        # the camera itself, a small part of the frustum
        body = center + 0.06 * (corners - center)
        self.add_polygon(body, color=color, alpha=0.9)
        self.add_text(center, name, color, fontsize=9, weight="bold", ha=side, va="top")

    def add_marker(self, corners, outline, text):
        """Draw the border of the image and optionally the target at the distance of a marker."""
        color = text_color().name()
        self.add_line(corners, closed=True, color=color, linewidth=0.8, linestyle=":")
        if outline is not None:
            self.add_line(outline, closed=True, color=color, linewidth=0.8, linestyle="--")
        self.add_text(corners[1], text, color, fontsize=9)

    def add_target(self, outline, color, number=None, selected=False):
        """Draw a target, only filled when it has a number."""
        if selected:
            color = highlight_color()
        if number is None:
            self.add_line(outline, closed=True, color=color, linewidth=1.2)
            return
        self.add_line(outline, closed=True, color=color, linewidth=2 if selected else 1)
        self.add_polygon(outline, facecolor=color, alpha=0.25)
        center = np.mean(outline, axis=0)
        self.centers.append(to_plot(center)[0])
        self.add_text(center, str(number), text_color().name(), fontsize=8, ha="center")

    def finish(self):
        """Use the same scale for all directions and draw the result."""
        points = np.vstack(self.points)
        low, high = points.min(axis=0), points.max(axis=0)
        size = np.maximum(high - low, 1e-3)
        for set_limits, a, s in zip(
            (self.axes.set_xlim3d, self.axes.set_ylim3d, self.axes.set_zlim3d), low, size
        ):
            set_limits(a, a + s)
        self.aspect = size
        self.set_zoom(self.zoom)
