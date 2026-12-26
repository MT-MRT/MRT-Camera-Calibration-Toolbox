from collections import Counter

import cv2
import numpy as np

# larger images are reduced to this size in pixels, which is faster and
# also finds the circles more reliably
MAX_SIZE = 1000
# smallest target which is accepted, in features
MIN_FEATURES = 9


def detect_target(image):
    """Detect type and size of the calibration target in an image.

    Args:
        image: Grayscale image.

    Returns:
        tuple or None: (pattern_type, width, height) with the untranslated
            name of the pattern type, or None if no target is found.
    """
    if min(image.shape) < 10:
        return None
    scale = MAX_SIZE / max(image.shape)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # The squares of a chessboard also look like an asymmetric grid, and the gaps
    # of a circle grid like a chessboard. Both have fewer features than the target.
    targets = [t for t in (detect_chessboard(image), detect_circle_grid(image)) if t]
    return max(targets, key=lambda t: t[1] * t[2], default=None)


def most_common_target(targets):
    """Return the target found in most images.

    Args:
        targets: Results of detect_target(), can contain None.

    Returns:
        tuple: (target, number of images with this target), (None, 0) if no
            target was found.
    """
    counts = Counter(t for t in targets if t is not None)
    if not counts:
        return None, 0
    # parts of a target look like a smaller one, prefer the larger for a tie
    return max(counts.items(), key=lambda item: (item[1], item[0][1] * item[0][2]))


def detect_chessboard(image):
    """Detect a chessboard of unknown size, see detect_target()."""
    # very large squares are not always found, but in a smaller image they are
    small = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for im in (image, 255 - image, small):
        # start with a small board and extend it as far as possible
        found, corners, meta = cv2.findChessboardCornersSBWithMeta(
            im, (3, 3), flags=cv2.CALIB_CB_LARGER + cv2.CALIB_CB_EXHAUSTIVE
        )
        if not found:
            continue
        rows, columns = meta.shape[:2]
        markers = find_markers(im, corners.reshape(rows, columns, 2))
        if markers is None:
            continue
        # a radon target has three markers, one can be hidden by a reflection
        name = "Radon Chessboard" if 2 <= np.count_nonzero(markers) <= 4 else "Chessboard"
        return name, max(rows, columns), min(rows, columns)
    return None


def find_markers(image, corners):
    """Find the squares with a dot in their center.

    Args:
        image: Grayscale image.
        corners: Corners of the chessboard with shape (rows, columns, 2), NaN for hidden
            ones.

    Returns:
        numpy.ndarray or None: Whether each square (rows - 1, columns - 1) has a dot,
            None if the squares are not alternately black and white, e.g. for the gaps
            of a circle grid.
    """

    def brightness(s, t):
        """Return the brightness of all squares at a relative position."""
        top = corners[:-1, :-1] * (1 - s) + corners[:-1, 1:] * s
        bottom = corners[1:, :-1] * (1 - s) + corners[1:, 1:] * s
        points = np.nan_to_num(top * (1 - t) + bottom * t).astype(np.float32)
        return cv2.remap(image, points[..., 0], points[..., 1], cv2.INTER_LINEAR).astype(float)

    # close to the corners of the squares, outside of circles and dots
    outside = np.stack([brightness(s, t) for s in (0.17, 0.83) for t in (0.17, 0.83)])
    square = np.median(outside, axis=0)
    is_white = np.indices(square.shape).sum(axis=0) % 2 == 0
    # all four corners of the square are known
    known = np.isfinite(corners).all(axis=2)
    known = known[:-1, :-1] & known[:-1, 1:] & known[1:, :-1] & known[1:, 1:]
    if not (known & is_white).any() or not (known & ~is_white).any():
        return None
    if square[known & is_white].mean() < square[known & ~is_white].mean():
        is_white = ~is_white
    white, black = np.median(square[known & is_white]), np.median(square[known & ~is_white])
    contrast = white - black
    correct = (outside > (white + black) / 2) == is_white
    if contrast < 25 or correct[:, known].mean() < 0.9:
        return None
    # dots have the opposite color of their square
    difference = np.where(is_white, square - brightness(0.5, 0.5), brightness(0.5, 0.5) - square)
    return known & (difference > contrast / 2)


def detect_circle_grid(image):
    """Detect a circle grid of unknown size, see detect_target()."""
    best, n_best = None, 0
    for _, grid in find_circle_grids(image):
        target = circle_grid_size(grid)
        if target and target[1] * target[2] > n_best:
            best, n_best = target, target[1] * target[2]
    return best


def find_asymmetric_grid(image, width, height):
    """Find the circles of an asymmetric grid.

    cv2.findCirclesGrid() is not sufficient: it fails when there are other dots
    next to the target, and returns a wrong order for an even width.

    Args:
        image: Grayscale image.
        width: Number of rows with circles, alternately shifted.
        height: Number of circles in each of these rows.

    Returns:
        numpy.ndarray or None: Centers with shape (width * height, 2) in the order
            of create_asymmetric_grid_pattern(), None if the grid is not found.
    """
    for points, grid in find_circle_grids(image):
        # positions along the rows and columns, see circle_grid_size()
        grid = np.column_stack([grid[:, 0] + grid[:, 1], grid[:, 0] - grid[:, 1]])
        keep = without_sparse_borders(grid)
        if np.count_nonzero(keep) != width * height:
            continue
        features = order_asymmetric_grid(points[keep], grid[keep], width, height)
        if features is not None:
            return features
    return None


def order_asymmetric_grid(points, grid, width, height):
    """Sort the circles of a complete asymmetric grid.

    Args:
        points: Centers of the circles with shape (width * height, 2).
        grid: Integer positions of the circles along the rows and columns.
        width, height: Size of the grid, see find_asymmetric_grid().

    Returns:
        numpy.ndarray or None: Sorted centers, None if the size is different.
    """
    grid = grid - grid.min(axis=0)
    best, best_score = None, None
    for swapped in (False, True):
        u, v = grid.T[::-1] if swapped else grid.T
        if (u.max() + 1, v.max() + 1) != (width, 2 * height):
            continue
        for u_flipped in (u, width - 1 - u):
            for v_flipped in (v, 2 * height - 1 - v):
                # the first row is not shifted, the second one is
                if np.any((u_flipped + v_flipped) % 2):
                    continue
                features = points[np.lexsort((v_flipped, u_flipped))]
                rows = features.reshape(width, height, 2)
                x, y = (rows[-1] - rows[0]).mean(axis=0)
                x2, y2 = (rows[:, -1] - rows[:, 0]).mean(axis=0)
                # Several orders are correct. Use the one of OpenCV for an odd
                # width. For an even width the target looks the same after half
                # a turn, start at the left or top for the same order in both
                # cameras.
                score = (x * y2 - y * x2 < 0, x + y)
                if best_score is None or score > best_score:
                    best, best_score = features, score
    return best


def find_symmetric_grid(image, width, height):
    """Find the circles of a symmetric grid.

    cv2.findCirclesGrid() often fails when there are other dots next to the target.

    Args:
        image: Grayscale image.
        width, height: Number of circles in both directions.

    Returns:
        numpy.ndarray or None: Centers with shape (width * height, 2) in the order
            of create_symmetric_grid_pattern(), None if the grid is not found.
    """
    for points, grid in find_circle_grids(image):
        keep = without_sparse_borders(grid)
        if np.count_nonzero(keep) != width * height:
            continue
        features = order_symmetric_grid(points[keep], grid[keep], width, height)
        if features is not None:
            return features
    return None


def order_symmetric_grid(points, grid, width, height):
    """Sort the circles of a complete symmetric grid in the same way as OpenCV.

    Args:
        points: Centers of the circles with shape (width * height, 2).
        grid: Integer positions of the circles in the grid.
        width, height: Number of circles in both directions.

    Returns:
        numpy.ndarray or None: Sorted centers, None if the size is different.
    """
    size = tuple(np.ptp(grid, axis=0) + 1)
    if size not in ((width, height), (height, width)):
        return None
    rows = points[np.lexsort(grid.T[::-1])].reshape(*size, 2)
    if size != (width, height):
        rows = rows.transpose(1, 0, 2)
    # start at the corner in the upper left
    if (rows[-1, 0] - rows[0, 0]).sum() < 0:
        rows = rows[::-1]
    if (rows[0, -1] - rows[0, 0]).sum() < 0:
        rows = rows[:, ::-1]
    # both directions of a square grid are possible, start with the horizontal one
    if width == height and rows[-1, 0, 1] < rows[0, -1, 1]:
        rows = rows.transpose(1, 0, 2)
    return rows.reshape(-1, 2)


def find_circle_grids(image):
    """Find grids of circles, which can be incomplete or have additional dots.

    Args:
        image: Grayscale image.

    Yields:
        tuple: Centers of the circles with shape (n, 2) and their integer grid
            positions with shape (n, 2).
    """
    for im in (image, 255 - image):
        points = find_dark_blobs(im)
        if len(points) < MIN_FEATURES:
            continue
        # start in the middle, some of the blobs may not belong to the target
        distance = np.linalg.norm(points - np.median(points, axis=0), axis=1)
        for start in np.argsort(distance)[:6]:
            indices, grid = connect_grid(points, int(start))
            yield points[indices], grid


def find_dark_blobs(image):
    """Return the centers of dark ellipses with shape (n, 2)."""
    # the limits are defined for images of the size MAX_SIZE
    scale = max(1, max(image.shape) / MAX_SIZE)
    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 0
    params.filterByArea = True
    params.minArea = 15 * scale**2
    params.maxArea = max(image.size / 50, params.minArea + 1)
    params.minDistBetweenBlobs = 5 * scale
    params.filterByConvexity = True
    params.minConvexity = 0.9
    # circles are ellipses in an oblique view
    params.filterByCircularity = False
    params.filterByInertia = True
    params.minInertiaRatio = 0.15
    keypoints = cv2.SimpleBlobDetector_create(params).detect(image)
    return np.array([k.pt for k in keypoints]).reshape(-1, 2)


def connect_grid(points, start):
    """Connect neighboring points to a grid.

    The steps to the next neighbors are adapted from point to point, so the
    grid follows perspective and lens distortion.

    Args:
        points: Points with shape (n, 2).
        start: Index of the first point.

    Returns:
        tuple: Indices of the connected points with shape (m,) and their integer
            grid positions with shape (m, 2).
    """
    steps = points - points[start]
    lengths = np.linalg.norm(steps, axis=1)
    neighbors = np.argsort(lengths)[1:9]
    first = steps[neighbors[0]]
    second = None
    for k in neighbors[1:]:
        # sine of the angle between both steps
        area = abs(first[0] * steps[k][1] - first[1] * steps[k][0])
        if area > 0.6 * lengths[neighbors[0]] * lengths[k]:
            second = steps[k]
            break
    if second is None:
        return np.array([start]), np.zeros((1, 2), int)

    grid = {(0, 0): start}
    used = {start}
    queue = [((0, 0), first, second)]
    # the queue grows during the loop
    for (a, b), first, second in queue:
        point = points[grid[a, b]]
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            position = (a + da, b + db)
            if position in grid:
                continue
            step = da * first + db * second
            distance = np.linalg.norm(points - point - step, axis=1)
            k = int(distance.argmin())
            if k in used or distance[k] > 0.3 * np.linalg.norm(step):
                continue
            grid[position] = k
            used.add(k)
            new_step = (points[k] - point) * (da + db)
            queue.append((position, new_step if da else first, new_step if db else second))
    return np.array(list(grid.values())), np.array(list(grid))


def without_sparse_borders(grid):
    """Exclude outer lines with only a few points, e.g. from a printed text.

    Args:
        grid: Integer grid positions with shape (n, 2).

    Returns:
        numpy.ndarray: True for each point which belongs to the grid.
    """
    keep = np.ones(len(grid), bool)
    n = 0
    while n != np.count_nonzero(keep):
        n = np.count_nonzero(keep)
        for axis in (0, 1):
            lines, counts = np.unique(grid[keep, axis], return_counts=True)
            sparse = counts < np.median(counts) / 2
            for i in (0, -1):
                if sparse[i]:
                    keep &= grid[:, axis] != lines[i]
    return keep


def circle_grid_size(grid):
    """Return the target for the grid positions of connect_grid().

    Args:
        grid: Integer grid positions with shape (n, 2).

    Returns:
        tuple or None: (pattern_type, width, height), None if the grid has gaps.
    """
    symmetric = grid[without_sparse_borders(grid)]
    rows, columns = (int(n) for n in np.ptp(symmetric, axis=0) + 1)
    if len(symmetric) >= MIN_FEATURES and min(rows, columns) > 2:
        if rows * columns == len(symmetric):
            return "Symmetric Grid", max(rows, columns), min(rows, columns)

    # The nearest neighbors of an asymmetric grid are on the diagonals. In
    # the direction of its rows and columns only every second position is used.
    a, b = grid.T
    asymmetric = np.column_stack([a + b, a - b])
    asymmetric = asymmetric[without_sparse_borders(asymmetric)]
    width, columns = (int(n) for n in np.ptp(asymmetric, axis=0) + 1)
    if len(asymmetric) >= MIN_FEATURES and min(width, columns) > 2:
        if width * columns == 2 * len(asymmetric):
            # The height is half of an even number. If both are even, the
            # same points are described by two sizes, use the wider one.
            if columns % 2 or (width % 2 == 0 and columns > width):
                width, columns = columns, width
            return "Asymmetric Grid", width, columns // 2
    return None
