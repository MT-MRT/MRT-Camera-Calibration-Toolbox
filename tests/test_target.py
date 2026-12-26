"""Detect type and size of the target without any input."""

import cv2
import generate_examples as ge
import numpy as np
import pytest

from toolboxClass.load_functions import detect_features, get_file_list, select_poses
from toolboxClass.pattern_functions import (
    create_asymmetric_grid_pattern,
    create_symmetric_grid_pattern,
)
from toolboxClass.target_functions import detect_target, find_symmetric_grid, most_common_target


@pytest.mark.parametrize("quality", ge.QUALITIES)
@pytest.mark.parametrize("name", [n for n, d in ge.DATASETS.items() if not d.partial])
def test_example_images(examples, name, quality):
    d = ge.DATASETS[name]
    for folder in examples(name, quality):
        targets = [detect_target(ge.read_image(f)) for f in get_file_list(folder, [".png"])]
        target, n_found = most_common_target(targets)
        assert target == (d.pattern, d.width, d.height)
        assert n_found > ge.N_IMAGES / 2


def draw(pattern, width, height):
    dataset = ge.Dataset(pattern, width, height, 50.0, [])
    image = ge.draw_target(dataset)[0]
    return cv2.copyMakeBorder(image, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)


@pytest.mark.parametrize(
    "pattern, width, height",
    [
        ("Chessboard", 5, 4),
        ("Chessboard", 12, 9),
        ("Symmetric Grid", 5, 4),
        ("Symmetric Grid", 15, 10),
        ("Asymmetric Grid", 11, 4),
        ("Asymmetric Grid", 14, 5),
        ("Asymmetric Grid", 7, 5),
    ],
)
@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("rotated", [False, True])
def test_other_sizes(pattern, width, height, inverted, rotated):
    image = draw(pattern, width, height)
    if inverted:
        image = 255 - image
    if rotated:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    assert detect_target(image) == (pattern, width, height)


def test_same_asymmetric_grid_with_two_sizes():
    assert detect_target(draw("Asymmetric Grid", 10, 7)) == ("Asymmetric Grid", 14, 5)


def test_text_next_to_circles():
    image = draw("Symmetric Grid", 9, 6)
    image = cv2.copyMakeBorder(image, 200, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
    # A dot which continues the fifth column of the grid. The first circle is
    # at (155, 355) and the distance of the circles is 150 pixels.
    assert image[355, 155] == image[355, 755] == 0
    cv2.circle(image, (755, 205), 20, 0, -1)
    assert detect_target(image) == ("Symmetric Grid", 9, 6)


@pytest.mark.parametrize("size", [(1, 1), (10, 10), (480, 640)])
def test_no_target(size):
    assert detect_target(np.full(size, 128, np.uint8)) is None
    noise = np.random.default_rng(0).integers(0, 256, size, np.uint8)
    assert detect_target(noise) is None


def test_most_common_target():
    small, large = ("Chessboard", 5, 4), ("Chessboard", 9, 6)
    assert most_common_target([small, None, large, small]) == (small, 2)
    assert most_common_target([small, large]) == (large, 1)
    assert most_common_target([None]) == (None, 0)
    assert most_common_target([]) == (None, 0)


# positions of the circles


def create_pattern(pattern):
    if pattern == "Symmetric Grid":
        return create_symmetric_grid_pattern
    return create_asymmetric_grid_pattern


def check_order(features, width, height, tolerance, create=create_asymmetric_grid_pattern):
    """Check that each feature belongs to its object point."""
    points = create(width, height, 50.0)[:, :2]
    features = features.reshape(-1, 2)
    homography, _ = cv2.findHomography(points, features)
    projected = cv2.perspectiveTransform(points[:, None], homography)[:, 0]
    assert np.abs(projected - features).max() < tolerance


@pytest.mark.parametrize("width, height", [(9, 4), (11, 4), (7, 5), (14, 5), (10, 7), (8, 4)])
@pytest.mark.parametrize("rotation", [None, 0, 1, 2])
def test_order_of_asymmetric_grid(width, height, rotation):
    image = draw("Asymmetric Grid", width, height)
    if rotation is not None:
        image = cv2.rotate(image, rotation)
    found, features = detect_features(image, "", height, width, is_asymmetric=True)
    assert found
    check_order(features, width, height, 0.5)


def test_same_order_as_opencv(examples):
    for path in get_file_list(examples("asymmetric_640x480")[0], [".png"]):
        image = ge.read_image(path)
        found, expected = cv2.findCirclesGrid(image, (4, 9), flags=cv2.CALIB_CB_ASYMMETRIC_GRID)
        assert found
        features = detect_features(image, "", 4, 9, is_asymmetric=True)[1]
        assert np.allclose(features.reshape(-1, 2), expected.reshape(-1, 2), atol=0.5)


@pytest.mark.parametrize(
    "pattern, width, height", [("Asymmetric Grid", 14, 5), ("Symmetric Grid", 15, 10)]
)
def test_large_oblique_grid_with_text(pattern, width, height):
    """Similar to the photos of a phone, OpenCV does not find these targets."""
    image = draw(pattern, width, height)
    h, w = image.shape
    # small dots above the target, like a printed text
    image = cv2.copyMakeBorder(image, 100, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
    for x in range(w // 2 - 100, w // 2 + 100, 40):
        cv2.circle(image, (x, 90), 6, 0, -1)
    corners = np.array([[0, 0], [w, 0], [w, h + 100], [0, h + 100]], np.float32)
    view = np.array([[900, 700], [3000, 400], [3700, 2700], [400, 2300]], np.float32)
    homography = cv2.getPerspectiveTransform(corners, view)
    image = cv2.warpPerspective(image, homography, (4080, 3060), borderValue=128)
    symmetric = pattern == "Symmetric Grid"
    found, features = detect_features(
        image, "", height, width, is_asymmetric=not symmetric, is_symmetric=symmetric
    )
    assert found
    check_order(features, width, height, 3, create_pattern(pattern))


@pytest.mark.parametrize("width, height", [(7, 6), (15, 10), (6, 7), (6, 6)])
@pytest.mark.parametrize("angle", range(1, 360, 40))
def test_order_of_symmetric_grid(width, height, angle):
    image = draw("Symmetric Grid", width, height)
    h, w = image.shape
    rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 640 / np.hypot(w, h))
    rotation[:, 2] += 350 - w / 2, 350 - h / 2
    image = cv2.warpAffine(image, rotation, (700, 700), flags=cv2.INTER_AREA, borderValue=255)
    features = find_symmetric_grid(image, width, height)
    assert features is not None
    check_order(features, width, height, 0.5, create_symmetric_grid_pattern)
    # same order as OpenCV
    found, expected = cv2.findCirclesGrid(image, (height, width), flags=cv2.CALIB_CB_SYMMETRIC_GRID)
    if found:
        assert np.allclose(features, expected.reshape(-1, 2), atol=0.5)


def test_wrong_size_of_asymmetric_grid():
    image = draw("Asymmetric Grid", 14, 5)
    for width, height in ((12, 5), (14, 4), (9, 4)):
        assert not detect_features(image, "", height, width, is_asymmetric=True)[0]


def test_symmetric_grid_is_not_found():
    # a second attempt with OpenCV 5 raised an error
    image = draw("Symmetric Grid", 5, 4)
    assert detect_features(image, "", 9, 8, is_symmetric=True) == (False, None)


@pytest.mark.parametrize("n, n_max, expected", [(3, 5, [0, 1, 2]), (100, 4, [0, 25, 50, 75])])
def test_select_poses(n, n_max, expected):
    files = [["%s%d" % (camera, i) for i in range(n)] for camera in "ab"]
    assert select_poses(files, n_max) == [("a%d" % i, "b%d" % i) for i in expected]
    assert select_poses([[], []], n_max) == []
