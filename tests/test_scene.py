"""Tests of the calculated positions for the 3D view."""

import cv2
import numpy as np
import pytest

from toolboxClass.pattern_functions import create_chessboard_pattern
from toolboxClass.scene_functions import (
    calculate_target_poses,
    frustum_corners,
    outline_indices,
    second_to_first_camera,
    select_markers,
)

K = np.array([[700, 0, 320], [0, 710, 240], [0, 0, 1]], float)
PATTERN = create_chessboard_pattern(9, 6, 50)


def test_target_poses_of_two_cameras():
    d = np.array([0.1, -0.05, 0.001, 0.002, 0])
    r, t = np.array([0.3, -0.2, 0.1]), np.array([-150.0, -100, 900])
    R = cv2.Rodrigues(np.array([0.02, 0.3, -0.05]))[0]
    T = np.array([[-200.0], [5], [30]])
    expected = PATTERN.reshape(-1, 3) @ cv2.Rodrigues(r)[0].T + t
    r2, t2 = cv2.Rodrigues(R @ cv2.Rodrigues(r)[0])[0], R @ t.reshape(3, 1) + T
    features = [cv2.projectPoints(PATTERN, *pose, K, d)[0] for pose in ((r, t), (r2, t2))]
    first, second = [calculate_target_poses(PATTERN, [f], K, d)[0] for f in features]
    assert np.allclose(first, expected, atol=0.1)
    # the same position calculated with the second camera
    assert np.allclose(second_to_first_camera(second, R, T), expected, atol=0.1)


def test_frustum_corners():
    corners = frustum_corners(K, (480, 640), 2)
    assert np.allclose(corners[:, 2], 2)
    pixels = cv2.projectPoints(corners, np.zeros(3), np.zeros(3), K, None)[0].reshape(-1, 2)
    assert np.allclose(pixels, [[0, 0], [640, 0], [640, 480], [0, 480]])


def test_outline():
    points = PATTERN.reshape(-1, 3)
    corners = {(x, y, 0) for x in (0, points[:, 0].max()) for y in (0, points[:, 1].max())}
    assert {tuple(p) for p in points[outline_indices(PATTERN)]} >= corners


@pytest.mark.parametrize(
    "farthest, shown_range, markers",
    [
        (0.78, None, [0.1, 0.2, 0.5, 1]),
        (1, None, [0.1, 0.2, 0.5, 1]),
        (0.78, 5, [0.5, 1, 2, 3, 5]),
        (4, 0.5, [0.1, 0.2, 0.5]),
        (1000, None, [10, 20, 50, 100]),
    ],
)
def test_select_markers(farthest, shown_range, markers):
    assert select_markers(farthest, shown_range) == markers
