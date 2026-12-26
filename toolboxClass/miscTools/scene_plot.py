"""3D drawing of the cameras and targets, used by the program and the report."""

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# colors of both cameras
CAMERA_COLORS = ("#5095c8", "#e08a2c")
# elevation and azimuth of the views, all except the first one are drawn without
# perspective to compare lengths
PERSPECTIVE = (25, -60)
TOP = (90, -90)
SIDE = (0, 0)
CAMERA = (0, -90)
ZOOM_LIMITS = (0.5, 20)
DEFAULT_ZOOM = 1.3


def to_plot(points):
    """Convert camera coordinates (x right, y down, z forward) to the ones of the plot."""
    points = np.asarray(points, float).reshape(-1, 3)
    return np.column_stack([points[:, 0], points[:, 2], -points[:, 1]])


class ScenePlot:
    """Draws cameras, frustums, targets and markers with 3D axes, all lengths are in m."""

    def use_axes(self, axes):
        """Prepare drawing, no constructor because Qt calls it for widgets."""
        self.axes = axes
        self.zoom = DEFAULT_ZOOM
        self.aspect = np.ones(3)
        self.points = []
        self.centers = []

    def line_color(self):
        """Return the color of the markers and texts."""
        return "black"

    def selected_color(self):
        return "#9a1046"

    def set_view(self, angles):
        """Look from another direction, shows everything."""
        self.axes.view_init(*angles)
        self.axes.set_proj_type("persp" if angles == PERSPECTIVE else "ortho")
        self.set_zoom(DEFAULT_ZOOM)

    def set_zoom(self, zoom):
        self.zoom = min(max(zoom, ZOOM_LIMITS[0]), ZOOM_LIMITS[1])
        self.axes.set_box_aspect(self.aspect, zoom=self.zoom)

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
        color = self.line_color()
        self.add_line(corners, closed=True, color=color, linewidth=0.8, linestyle=":")
        if outline is not None:
            self.add_line(outline, closed=True, color=color, linewidth=0.8, linestyle="--")
        self.add_text(corners[1], text, color, fontsize=9)

    def add_target(self, outline, color, number=None, selected=False):
        """Draw a target, only filled when it has a number."""
        if selected:
            color = self.selected_color()
        if number is None:
            self.add_line(outline, closed=True, color=color, linewidth=1.2)
            return
        self.add_line(outline, closed=True, color=color, linewidth=2 if selected else 1)
        self.add_polygon(outline, facecolor=color, alpha=0.25)
        center = np.mean(outline, axis=0)
        self.centers.append(to_plot(center)[0])
        self.add_text(center, str(number), self.line_color(), fontsize=8, ha="center")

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
