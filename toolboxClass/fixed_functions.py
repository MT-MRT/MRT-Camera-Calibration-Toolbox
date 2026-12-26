"""Intrinsic parameters with fixed values, they are not changed by the calibration."""

import cv2
import numpy as np

# parameters which can only be fixed together and their flag
GROUPS = {
    ("fx", "fy"): cv2.CALIB_FIX_FOCAL_LENGTH,
    ("cx", "cy"): cv2.CALIB_FIX_PRINCIPAL_POINT,
    ("k1",): cv2.CALIB_FIX_K1,
    ("k2",): cv2.CALIB_FIX_K2,
    ("p1", "p2"): cv2.CALIB_FIX_TANGENT_DIST,
    ("k3",): cv2.CALIB_FIX_K3,
}
PARAMETERS = [name for group in GROUPS for name in group]
# position in the camera matrix
MATRIX = {"fx": (0, 0), "fy": (1, 1), "cx": (0, 2), "cy": (1, 2)}
# order of the distortion coefficients
DISTORTION = ("k1", "k2", "p1", "p2", "k3")


def parameters_from_matrices(camera_matrix, dist_coefs):
    """Return a dictionary with the values of all intrinsic parameters."""
    values = {name: float(camera_matrix[i]) for name, i in MATRIX.items()}
    values.update(zip(DISTORTION, map(float, np.ravel(dist_coefs))))
    return values


def set_fixed_values(camera_matrix, dist_coefs, fixed, offset=(0, 0)):
    """Return copies of the camera matrix and distortion with the fixed values.

    Args:
        camera_matrix: 3x3 camera matrix.
        dist_coefs: 5x1 distortion coefficients.
        fixed: Dictionary with the names and values of the fixed parameters.
        offset: Position (x, y) of the camera image in a larger image.
    """
    c, d = np.array(camera_matrix, float), np.array(dist_coefs, float)
    for name, value in fixed.items():
        if name in MATRIX:
            c[MATRIX[name]] = value + {"cx": offset[0], "cy": offset[1]}.get(name, 0)
        else:
            d[DISTORTION.index(name)] = value
    return c, d


def fixed_flags(fixed, flags=0):
    """Return the calibration flags for a camera with fixed values.

    Args:
        fixed: Dictionary with the names and values of the fixed parameters.
        flags: Flags used for all cameras, the fixed values are more important.
    """
    if not fixed:
        return flags
    for group, flag in GROUPS.items():
        if group[0] in fixed:
            flags |= flag
    if "fx" in fixed:
        flags &= ~cv2.CALIB_FIX_ASPECT_RATIO
    if "p1" in fixed:
        # would set them to zero
        flags &= ~cv2.CALIB_ZERO_TANGENT_DIST
    # OpenCV ignores the values without this flag
    return flags | cv2.CALIB_USE_INTRINSIC_GUESS


def fixed_by_flags(flags):
    """Return the names of the parameters which are not optimized because of the flags."""
    if flags & cv2.CALIB_ZERO_TANGENT_DIST:
        flags |= cv2.CALIB_FIX_TANGENT_DIST
    return {name for group, flag in GROUPS.items() if flags & flag for name in group}
