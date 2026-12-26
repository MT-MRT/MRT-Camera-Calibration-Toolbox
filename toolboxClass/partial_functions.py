"""Detection of radon targets which are only partially visible.

The three dots of the target define which corners are seen. Hidden corners are NaN, so the
features of every image have the same order and number as for a complete target.
"""

import cv2
import numpy as np

from toolboxClass.target_functions import find_markers

# OpenCV sometimes connects the wrong corners: the grid is sheared or rows are missing. These
# matrices transform its positions (column, row) to the ones on the target.
CORRECTIONS = [np.array([[1, 0], [0, 1]])]
CORRECTIONS += [np.array([[1, i], [0, 1]]) for i in (1, -1, 2, -2)]
CORRECTIONS += [np.array([[1, 0], [i, 1]]) for i in (1, -1, 2, -2)]
CORRECTIONS += [np.array([[2, i], [0, 1]]) for i in (0, 1, -1)]
CORRECTIONS += [np.array([[1, 0], [i, 2]]) for i in (0, 1, -1)]
# dots of a radon target
N_DOTS = 3
# smallest number of visible corners, for two cameras corners seen by both of them
MIN_CORNERS = 12
# smallest distance between two corners in pixels
MIN_SPACING = 7
# largest distance between the expected and the real position of a corner, in squares
MAX_DEVIATION = 0.15
# smallest difference between black and white squares
MIN_CONTRAST = 15


def visible_corners(features):
    """Return which features (n, 1, 2) are visible as array (n,)."""
    return np.isfinite(features).all(axis=(1, 2))


def visible_points(object_points, *image_points):
    """Return only the points which are visible in all images.

    Args:
        object_points: Points of the target, shape (n, 3) or (n, 1, 3).
        image_points: Features (n, 1, 2) of the same target seen by one or several cameras.

    Returns:
        list: The visible object points, followed by the image points of each camera.
    """
    visible = np.all([visible_corners(p) for p in image_points], axis=0)
    return [p[visible] for p in (object_points, *image_points)]


def find_visible_grids(image, width, height):
    """Find the visible corners and dots, with several start positions.

    Args:
        image: Grayscale image.
        width, height: Number of corners of the complete target.

    Yields:
        tuple: (corners, dots), the corners with shape (rows, columns, 2) and NaN for hidden
            ones, clockwise like the target seen from the front, and the dots as set of
            squares (column, row).
    """
    for grid in find_start_grids(image):
        corners = extend_grid(image, grid, max(width, height))
        if corners is None:
            continue
        markers = find_markers(image, corners)
        if markers is not None:
            yield corners, {(int(c), int(r)) for r, c in np.argwhere(markers)}


def find_start_grids(image):
    """Find small parts of a chessboard, yields corners with shape (4, 4, 2)."""
    for im in (image, 255 - image):
        # large squares are only found in smaller images
        for scale in (1, 0.5, 0.75, 0.35):
            small = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            for size in ((4, 4), (3, 3)):
                found, corners, meta = cv2.findChessboardCornersSBWithMeta(
                    small, size, flags=cv2.CALIB_CB_LARGER + cv2.CALIB_CB_EXHAUSTIVE
                )
                if found:
                    # the centers of the pixels have integer positions
                    corners = (corners.reshape(*meta.shape[:2], 2) + 0.5) / scale - 0.5
                    along_row = corners[0, -1] - corners[0, 0]
                    along_column = corners[-1, 0] - corners[0, 0]
                    if along_row[0] * along_column[1] < along_row[1] * along_column[0]:
                        corners = corners[:, ::-1]
                    yield from correct_grid(image, corners)


def correct_grid(image, corners):
    """Correct a grid found by OpenCV, some of its corners can be wrong.

    Args:
        image: Grayscale image.
        corners: Corners with shape (rows, columns, 2).

    Yields:
        numpy.ndarray: Approximate corners (4, 4, 2) in the center of the grid.
    """
    rows, columns = corners.shape[:2]
    positions = np.argwhere(np.ones((rows, columns)))[:, ::-1]
    spacing = np.linalg.norm(np.diff(corners, axis=1), axis=2).min()
    # the lens distortion is small compared to the squares
    h, _ = cv2.findHomography(
        positions.astype(np.float32),
        corners.reshape(-1, 2).astype(np.float32),
        cv2.RANSAC,
        max(MAX_DEVIATION * spacing, 1),
    )
    if h is None:
        return
    area = np.argwhere(np.ones((4, 4)))[:, ::-1]
    for correction in CORRECTIONS:
        first = np.round(correction @ positions.mean(axis=0) - 1.5)
        points = (first + area) @ np.linalg.inv(correction).T
        grid = cv2.perspectiveTransform(points[None].astype(np.float32), h).reshape(4, 4, 2)
        inside = (grid >= 0) & (grid < image.shape[::-1])
        if inside.all() and find_markers(image, grid) is not None:
            yield grid


def extend_grid(image, start, size):
    """Find all visible corners next to the known ones.

    Args:
        image: Grayscale image.
        start: Approximate position of some corners with shape (rows, columns, 2).
        size: Largest number of corners in one direction.

    Returns:
        numpy.ndarray or None: Corners with shape (rows, columns, 2), NaN for hidden ones.
    """
    rows, columns = start.shape[:2]
    grid = np.full((rows + 2 * size, columns + 2 * size, 2), np.nan)
    grid[size : size + rows, size : size + columns] = start

    # check the known corners and add their neighbors until there are no new ones
    contrast = None
    candidates = [tuple(p) for p in np.argwhere(np.isfinite(grid[..., 0]))]
    checked = set()
    while candidates:
        found = {}
        for position in candidates:
            corner, difference = locate_corner(image, grid, position)
            if corner is not None and (contrast is None or difference * contrast[position] > 0):
                found[position] = corner, difference
            checked.add(position)
        if contrast is None:
            # black and white squares alternate, the sign shows which one is next to a corner
            if len(found) < 6:
                return None
            sign = np.where(np.indices(grid.shape[:2]).sum(axis=0) % 2, -1.0, 1.0)
            values = [d * sign[p] for p, (_, d) in found.items()]
            limit = np.median(values)
            contrast = sign * np.sign(limit)
            found = {p: v for p, v in found.items() if v[1] * contrast[p] > abs(limit) / 3}
            grid[:] = np.nan
        elif not found:
            break
        for position, (corner, _) in found.items():
            grid[position] = corner
        candidates = sorted(
            {
                (r + dr, c + dc)
                for r, c in found
                for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0))
                if 0 <= r + dr < grid.shape[0] and 0 <= c + dc < grid.shape[1]
            }
            - checked
        )
    known = np.argwhere(np.isfinite(grid[..., 0]))
    if len(known) < MIN_CORNERS:
        return None
    (top, left), (bottom, right) = known.min(axis=0), known.max(axis=0) + 1
    if min(bottom - top, right - left) < 3:
        return None
    return grid[top:bottom, left:right].astype(np.float32)


def locate_corner(image, grid, position):
    """Calculate the exact position of a corner from its neighbors and the image.

    Args:
        image: Grayscale image.
        grid: Known corners (rows, columns, 2), NaN for unknown ones.
        position: Row and column of the corner in the grid.

    Returns:
        tuple: (corner, difference), the brightness of two opposite squares minus the other
            ones. (None, 0) if there is no corner.
    """
    # a small area is not affected by the lens distortion
    first = np.maximum(np.subtract(position, 2), 0)
    area = grid[first[0] : position[0] + 3, first[1] : position[1] + 3]
    known = np.argwhere(np.isfinite(area[..., 0]))
    if len(known) < 4 or np.min(np.ptp(known, axis=0)) == 0:
        return None, 0
    offsets = (known + first - position)[:, ::-1].astype(np.float32)
    h, _ = cv2.findHomography(offsets, area[tuple(known.T)].astype(np.float32))
    if h is None:
        return None, 0

    def project(points):
        return cv2.perspectiveTransform(np.array([points], np.float32), h)[0]

    # the corner, half of the distance to its neighbors, and the squares around it
    points = project([(0, 0), (0.5, 0), (0, 0.5), (-0.5, 0), (0, -0.5)])
    spacing = 2 * np.linalg.norm(points[1:] - points[0], axis=1).min()
    if not np.isfinite(points).all() or spacing < MIN_SPACING:
        return None, 0
    window = int(np.clip(0.25 * spacing, 2, 10))
    limit = np.array(image.shape[::-1]) - 1 - window
    if (points[0] < window).any() or (points[0] > limit).any():
        return None, 0
    corner = cv2.cornerSubPix(
        image,
        points[:1].reshape(1, 1, 2).copy(),
        (window, window),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.005),
    ).reshape(2)
    moved = corner - points[0]
    if np.linalg.norm(moved) > MAX_DEVIATION * spacing:
        return None, 0
    squares = project([(0.2, 0.2), (-0.2, -0.2), (0.2, -0.2), (-0.2, 0.2)]) + moved
    a, b, c, d = cv2.remap(
        image, squares[None], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )[0].astype(float)
    difference = (a + b - c - d) / 2
    # both squares of the same color are brighter or darker than the other ones
    separation = min(a, b) - max(c, d) if difference > 0 else min(c, d) - max(a, b)
    if separation < max(abs(difference) / 2, MIN_CONTRAST):
        return None, 0
    return corner, difference


def rotate_grid(corners, dots):
    """Rotate the corners and dots of find_visible_grids() by 90 degrees."""
    columns = corners.shape[1]
    # the last column becomes the first row
    return np.rot90(corners), {(r, columns - 2 - c) for c, r in dots}


def find_dots(image, width, height):
    """Find the position of the dots on a target which is completely visible.

    Args:
        image: Grayscale image.
        width, height: Number of corners of the target.

    Returns:
        set or None: Squares (column, row) with a dot. The square (0, 0) is between the first
            two corners of the first two rows. None if the target is not completely visible.
    """
    for corners, dots in find_visible_grids(image, width, height):
        if corners.shape[:2] != (height, width):
            corners, dots = rotate_grid(corners, dots)
        complete = corners.shape[:2] == (height, width) and np.isfinite(corners).all()
        if complete and are_valid_dots(dots):
            return dots
    return None


def are_valid_dots(dots):
    """Return whether the dots define the visible part of the target without ambiguity."""
    if len(dots) != N_DOTS:
        return False
    # for several dots in one line the rotated target looks the same
    a, b, c = sorted(dots)
    return (b[0] - a[0]) * (c[1] - a[1]) != (b[1] - a[1]) * (c[0] - a[0])


def detect_partial_target(image, width, height, dots):
    """Detect the corners of a target, only its dots have to be visible.

    Args:
        image: Grayscale image.
        width, height: Number of corners of the complete target.
        dots: Position of the dots, see find_dots().

    Returns:
        numpy.ndarray or None: Features (width * height, 1, 2) in the order of
            create_chessboard_pattern(), NaN for hidden corners. None if the dots or too few
            corners are visible.
    """
    for corners, found in find_visible_grids(image, width, height):
        if len(found) != len(dots):
            continue
        for _ in range(4):
            # both are the same when only moved
            column, row = np.subtract(sorted(dots)[0], sorted(found)[0])
            rows, columns = corners.shape[:2]
            if (
                {(c + column, r + row) for c, r in found} == set(dots)
                and min(column, row) >= 0
                and column + columns <= width
                and row + rows <= height
            ):
                target = np.full((height, width, 2), np.nan, np.float32)
                target[row : row + rows, column : column + columns] = corners
                return target.transpose(1, 0, 2).reshape(-1, 1, 2)
            corners, found = rotate_grid(corners, found)
    return None
