import logging
import os

import numpy as np
from PySide6.QtWidgets import QLabel

from toolboxClass.miscTools.scaling import REFERENCE_DPI
from toolboxClass.miscTools.scene_plot import CAMERA, CAMERA_COLORS, PERSPECTIVE, SIDE, TOP
from toolboxClass.miscTools.scene_view import SceneView
from toolboxClass.miscTools.widgets import VariableCheckBox, VariableComboBox, push_button
from toolboxClass.scene_functions import (
    calculate_target_poses,
    frustum_corners,
    outline_indices,
    second_to_first_camera,
    select_markers,
)

logging.basicConfig(level=logging.ERROR)

# selectable distances of the last marker in m
RANGES = (0.5, 1, 2, 3, 5, 10)
# smallest size of the 3D view without scaling
MIN_SCENE_SIZE = (250, 150)
MM_PER_M = 1000


class Mixin:
    """3D view of the calibrated cameras and the targets."""

    def create_scene(self):
        """Function to create the tab with the 3D view."""
        self.scene = SceneView(
            round(REFERENCE_DPI * self.scaling), [round(s * self.scaling) for s in MIN_SCENE_SIZE]
        )
        controls = self.scene.controls
        for text, angles in (
            (self._("Perspective"), PERSPECTIVE),
            (self._("Top"), TOP),
            (self._("Side"), SIDE),
            (self._("Camera"), CAMERA),
        ):
            controls.addWidget(push_button(text, lambda angles=angles: self.scene.set_view(angles)))
        controls.addStretch(1)
        self.scene_ranges = {self._("Automatic"): None, **{"%g m" % r: r for r in RANGES}}
        controls.addWidget(QLabel(self._("Distance")))
        controls.addWidget(VariableComboBox(self.scene_range, self.scene_ranges))
        controls.addWidget(VariableCheckBox(self.scene_markers))
        controls.addWidget(QLabel(self._("Target at markers")))
        self.scene_range.changed.connect(self.update_scene)
        self.scene_markers.changed.connect(self.update_scene)
        self.scene.clicked.connect(self.select_target)
        self.add_hint(
            self.scene,
            self._(
                "Filled targets: position calculated with camera 1. Orange outlines: the same "
                "target calculated with camera 2, for a good calibration they are at the same "
                "place.\nDotted: field of view of camera 1 at the distance of the marker. "
                "Dashed: size of the target at this distance, if it fits into the image."
            ),
        )

    def select_target(self, index):
        """Function called after a click on a target in the 3D view."""
        self.updateSelectionperclick(index + 1, 0)

    def update_scene(self, *args):
        """Function to draw the 3D view, only when it is visible."""
        if self.tabs.currentWidget() is not self.scene:
            return
        # fx is zero only when reset
        calibrated = [self.camera_matrix[j][0][0] != 0 for j in range(self.n_cameras)]
        if self.n_cameras == 2 and not np.any(self.R_stereo):
            calibrated[1] = False
        # there are no cameras while a session is closed
        if not self.paths[0] or not calibrated or not all(calibrated):
            self.scene.clear(self._("Calibrate to see the cameras and targets."))
            return
        self.scene.clear()

        targets = self.target_positions()
        if not all(np.isfinite(t).all() for t in targets):
            self.scene.clear(self._("The positions of the targets can not be calculated."))
            return
        distances = targets[0][:, :, 2].mean(axis=1)
        selected = self.index.get()
        shown_range = self.scene_ranges[self.scene_range.get()]
        self.draw_scene(self.scene, targets, shown_range, self.scene_markers.get(), selected)

        # numbers for the selected target
        texts = []
        if 0 <= selected < len(distances):
            name = os.path.basename(self.paths[0][selected])
            texts.append(self._("%s: distance %.3f m") % (name, distances[selected]))
        if self.n_cameras == 2:
            # distance between the same points calculated with both cameras
            errors = np.linalg.norm(targets[0] - targets[1], axis=2).mean(axis=1) * MM_PER_M
            if 0 <= selected < len(errors):
                texts.append(self._("difference between the cameras %.2f mm") % errors[selected])
            texts.append(self._("mean difference of all targets %.2f mm") % errors.mean())
        self.scene.label.setText("  \u00b7  ".join(texts))

    def target_positions(self):
        """Function to calculate the points of each target in m for each camera.

        Returns:
            list: Array (images, points, 3) for each camera, both in the coordinates of the
                first camera.
        """
        targets = [
            np.array(
                calculate_target_poses(
                    self.object_pattern,
                    self.detected_features[j],
                    self.camera_matrix[j],
                    self.dist_coefs[j],
                )
            )
            for j in range(self.n_cameras)
        ]
        R, T = self.R_stereo, self.T_stereo
        if self.n_cameras == 2:
            targets[1] = np.array([second_to_first_camera(p, R, T) for p in targets[1]])
        return [t / MM_PER_M for t in targets]

    def draw_scene(self, scene, targets, shown_range=None, show_targets=True, selected=-1):
        """Function to draw the cameras, the markers and the targets.

        Args:
            scene: ScenePlot used for drawing.
            targets: Result of target_positions().
            shown_range: Distance of the last marker in m, None to include all targets.
            show_targets: Whether the size of the target is shown at the markers.
            selected: Index of the highlighted target.
        """
        R, T = self.R_stereo, self.T_stereo
        markers = select_markers(targets[0][:, :, 2].max(), shown_range)

        # cameras with their fields of view
        for j in range(self.n_cameras):
            corners = frustum_corners(self.camera_matrix[j], self.size[j], markers[-1])
            center = np.zeros(3)
            if j == 1:
                corners = second_to_first_camera(corners, R, T / MM_PER_M)
                center = second_to_first_camera(np.zeros((1, 3)), R, T / MM_PER_M)[0]
            scene.add_camera(
                center,
                corners,
                self._("Camera %d") % (j + 1),
                CAMERA_COLORS[j],
                # the text is besides the camera, not above the other one
                side="right" if j == 0 else "left",
            )
        outline = outline_indices(self.object_pattern)
        flat = self.object_pattern.reshape(-1, 3)[outline] / MM_PER_M
        if np.ptp(flat[:, 1]) > np.ptp(flat[:, 0]):
            # the longer side is horizontal like in the image
            flat = flat[:, [1, 0, 2]]
        flat = flat - (flat.min(axis=0) + flat.max(axis=0)) / 2
        for distance in markers:
            corners = frustum_corners(self.camera_matrix[0], self.size[0], distance)
            # only when the camera would see the complete target
            fits = np.all(np.ptp(flat, axis=0) <= np.ptp(corners, axis=0) + 1e-9)
            show_target = fits and show_targets
            scene.add_marker(
                corners, flat + corners.mean(axis=0) if show_target else None, "%g m" % distance
            )

        for i, points in enumerate(targets[0]):
            scene.add_target(points[outline], CAMERA_COLORS[0], i + 1, i == selected)
            if self.n_cameras == 2:
                scene.add_target(targets[1][i][outline], CAMERA_COLORS[1])
        scene.finish()
