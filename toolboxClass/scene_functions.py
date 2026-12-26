"""Position of the cameras and targets in space, to check the result of a calibration."""

import cv2
import numpy as np

from toolboxClass.partial_functions import visible_points

# distances of the markers in m
MARKERS = (0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 20, 50, 100)


def calculate_target_poses(object_pattern, features, camera_matrix, dist_coefs):
    """Calculate the points of all targets in the coordinate system of a camera.

    Args:
        object_pattern: Points of the target.
        features: List of the detected features of each image.
        camera_matrix: 3x3 camera matrix.
        dist_coefs: Distortion coefficients.

    Returns:
        list: Array (n, 3) with the points of each target, in the unit of object_pattern.
    """
    points = object_pattern.reshape(-1, 3)
    targets = []
    for f in features:
        _, r, t = cv2.solvePnP(*visible_points(points, f), camera_matrix, dist_coefs)
        targets.append(points @ cv2.Rodrigues(r)[0].T + t.reshape(3))
    return targets


def second_to_first_camera(points, R, T):
    """Transform points (n, 3) from the second to the first camera, X2 = R X1 + T."""
    return (points - np.reshape(T, 3)) @ R


def outline_indices(object_pattern):
    """Return the indices of the outer points of the target, in their order around it."""
    points = object_pattern.reshape(-1, 3)[:, :2].astype(np.float32)
    return cv2.convexHull(points, returnPoints=False).ravel()


def frustum_corners(camera_matrix, size, distance):
    """Return the points (4, 3) seen in the corners of the image at a distance.

    The distortion is ignored.

    Args:
        camera_matrix: 3x3 camera matrix.
        size: Size (h, w) of the image.
        distance: Distance along the optical axis.
    """
    h, w = size
    pixels = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float)
    return distance * pixels @ np.linalg.inv(np.asarray(camera_matrix, float)).T


def select_markers(farthest, shown_range=None):
    """Return the distances of the markers in m.

    Args:
        farthest: Distance of the farthest target in m.
        shown_range: Distance of the last marker, None to include all targets.
    """
    if shown_range is None:
        shown_range = next((m for m in MARKERS if m >= farthest), MARKERS[-1])
    # markers near to the camera would cover each other
    return [m for m in MARKERS if shown_range / 10 <= m <= shown_range]
