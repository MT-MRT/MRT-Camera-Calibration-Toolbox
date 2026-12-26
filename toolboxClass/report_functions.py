"""Calculate the numbers of the calibration report, without the GUI."""

import cv2
import numpy as np

from toolboxClass.partial_functions import visible_corners

# number of fields of the image in both directions, to check where features were seen
COVERAGE_FIELDS = 10
# an image is noticeable when its error is larger than the median multiplied with this factor
NOTICEABLE_ERROR = 2


def field_of_view(camera_matrix, size):
    """Return the horizontal and vertical field of view in degrees, without distortion.

    Args:
        camera_matrix: 3x3 camera matrix.
        size: Size (h, w) of the image.
    """
    angles = []
    for i, length in enumerate((size[1], size[0])):
        f, c = camera_matrix[i][i], camera_matrix[i][2]
        angles.append(float(np.degrees(np.arctan(c / f) + np.arctan((length - c) / f))))
    return angles


def distortion_map(camera_matrix, dist_coefs, size, n_points=41):
    """Calculate how far the lens distortion moves the points of the image.

    Args:
        camera_matrix: 3x3 camera matrix.
        dist_coefs: 5x1 distortion coefficients.
        size: Size (h, w) of the image.
        n_points: Number of calculated points in each direction.

    Returns:
        tuple: (x, y, displacement) with the positions in the image and the distance in pixels
            to the position without distortion, an array (n_points, n_points).
    """
    x = np.linspace(0, size[1] - 1, n_points)
    y = np.linspace(0, size[0] - 1, n_points)
    points = np.array(np.meshgrid(x, y), float).transpose(1, 2, 0).reshape(-1, 1, 2)
    matrix = np.asarray(camera_matrix, float)
    ideal = cv2.undistortPoints(points, matrix, np.asarray(dist_coefs, float), P=matrix)
    displacement = np.linalg.norm(points.reshape(-1, 2) - ideal.reshape(-1, 2), axis=1)
    return x, y, displacement.reshape(n_points, n_points)


def image_coverage(features, size):
    """Return the share of the image fields which contain at least one feature.

    Args:
        features: List with the features (n, 1, 2) of each image, NaN for hidden ones.
        size: Size (h, w) of the image.
    """
    points = np.concatenate([f[visible_corners(f)] for f in features]).reshape(-1, 2)
    counts = np.histogram2d(
        points[:, 0],
        points[:, 1],
        bins=COVERAGE_FIELDS,
        range=[[0, size[1]], [0, size[0]]],
    )[0]
    return float(np.mean(counts > 0))


def target_tilts(targets):
    """Return the angle in degrees between each target and the image plane.

    Args:
        targets: Points of each target (images, points, 3) in the coordinates of the camera.
    """
    tilts = []
    for points in targets:
        # the direction with the smallest extent is perpendicular to the target
        normal = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][2]
        tilts.append(np.degrees(np.arccos(min(abs(normal[2]), 1))))
    return np.array(tilts)


def visible_differences(features, projections):
    """Return the positions and errors (n, 2) of all visible features in pixels.

    Args:
        features: List with the features (n, 1, 2) of each image, NaN for hidden ones.
        projections: List with the calculated positions of the same features.
    """
    positions = np.concatenate([np.reshape(f, (-1, 2)) for f in features]).astype(float)
    calculated = np.concatenate([np.reshape(p, (-1, 2)) for p in projections])
    visible = np.isfinite(positions).all(axis=1)
    return positions[visible], (positions - calculated)[visible]


def rms_of_images(features, projections):
    """Return the RMS error of each image in pixels."""
    return np.array(
        [
            np.sqrt(np.mean(np.sum(visible_differences([f], [p])[1] ** 2, axis=1)))
            for f, p in zip(features, projections)
        ]
    )


def noticeable_images(errors):
    """Return the indices of the images with a much larger error than the other ones."""
    errors = np.asarray(errors)
    return [int(i) for i in np.flatnonzero(errors > NOTICEABLE_ERROR * np.median(errors))]


def mean_differences(positions, differences, size, n_columns=12):
    """Calculate the mean error in each region of the image, to find systematic errors.

    Args:
        positions: Positions (n, 2) of the features.
        differences: Their errors (n, 2).
        size: Size (h, w) of the image.
        n_columns: Number of regions side by side.

    Returns:
        tuple: (centers, means), both arrays (n, 2) for the regions with features.
    """
    length = size[1] / n_columns
    regions = np.floor(positions / length).astype(int)
    unique, inverse = np.unique(regions, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    counts = np.bincount(inverse)
    means = [np.bincount(inverse, weights=d) / counts for d in differences.T]
    return (unique + 0.5) * length, np.column_stack(means)
