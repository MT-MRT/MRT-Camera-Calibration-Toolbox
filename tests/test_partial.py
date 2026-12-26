"""Detection of targets which are only partially visible."""

import cv2
import generate_examples as ge
import numpy as np
import pytest

from toolboxClass.calibration_functions import calculate_error
from toolboxClass.load_functions import get_file_list
from toolboxClass.partial_functions import (
    are_valid_dots,
    detect_partial_target,
    find_dots,
    visible_corners,
    visible_points,
)

PARTIAL = [n for n, d in ge.DATASETS.items() if d.partial]
MARKERS = set(ge.RADON_MARKERS)


def rotated(dots, width, height):
    """Return the dots of the target rotated by 180 degrees."""
    return {(width - 2 - c, height - 2 - r) for c, r in dots}


def true_corners(name, quality, camera, index):
    d = ge.DATASETS[name]
    points = ge.feature_points(d)
    r, t = ge.camera_pose(d, *ge.poses(name, quality)[index], camera)
    return cv2.projectPoints(
        np.column_stack([points, np.zeros(len(points))]),
        r,
        t,
        ge.camera_matrix(d.cameras[camera]),
        ge.distortion(quality),
    )[0]


@pytest.mark.parametrize("quality", ge.QUALITIES)
@pytest.mark.parametrize("name", PARTIAL)
def test_visible_corners(examples, name, quality):
    d = ge.DATASETS[name]
    for j, folder in enumerate(examples(name, quality)):
        for i, path in enumerate(get_file_list(folder, [".png"])):
            image = ge.read_image(path)
            features = detect_partial_target(image, d.width, d.height, MARKERS)
            assert features is not None, path
            true = true_corners(name, quality, j, i)
            visible = visible_corners(features)
            errors = np.linalg.norm((features - true)[visible], axis=2)
            assert errors.mean() < 0.12 and errors.max() < 0.6, path
            # nothing is missing, except next to the border
            size = np.array(image.shape[::-1])
            inside = ((true > 12) & (true < size - 13)).all(axis=(1, 2))
            assert visible[inside].all(), path
            assert visible.all() == (i == ge.COMPLETE_IMAGE), path


@pytest.mark.parametrize("name", PARTIAL)
def test_dots_are_learned_from_complete_image(examples, name):
    d = ge.DATASETS[name]
    for folder in examples(name):
        for i, path in enumerate(get_file_list(folder, [".png"])):
            dots = find_dots(ge.read_image(path), d.width, d.height)
            if i == ge.COMPLETE_IMAGE:
                assert dots in (MARKERS, rotated(MARKERS, d.width, d.height))
            else:
                assert dots is None


@pytest.mark.parametrize("rotation", [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180])
def test_rotated_image(examples, rotation):
    path = get_file_list(examples(PARTIAL[0])[0], [".png"])[0]
    image = ge.read_image(path)
    features = detect_partial_target(image, 14, 9, MARKERS)
    other = detect_partial_target(cv2.rotate(image, rotation), 14, 9, MARKERS)
    assert features is not None and other is not None
    h, w = image.shape
    x, y = features[..., 0], features[..., 1]
    if rotation == cv2.ROTATE_180:
        expected = np.stack([w - 1 - x, h - 1 - y], axis=-1)
    else:
        expected = np.stack([h - 1 - y, x], axis=-1)
    both = visible_corners(features) & visible_corners(other)
    assert both.sum() > 40
    # the same corner of the target has the same index
    assert np.abs(expected - other)[both].max() < 0.5


def test_inverted_image(examples):
    """Targets can be inverted for infrared cameras."""
    image = ge.read_image(get_file_list(examples(PARTIAL[0])[0], [".png"])[0])
    features = detect_partial_target(image, 14, 9, MARKERS)
    other = detect_partial_target(255 - image, 14, 9, MARKERS)
    assert features is not None and other is not None
    both = visible_corners(features) & visible_corners(other)
    assert both.sum() > 40
    assert np.abs(features - other)[both].max() < 0.5


def test_not_detected(examples):
    image = ge.read_image(get_file_list(examples(PARTIAL[0])[0], [".png"])[ge.COMPLETE_IMAGE])
    # dots at another position, a too small target and hidden dots
    assert detect_partial_target(image, 14, 9, {(0, 0), (0, 1), (1, 1)}) is None
    assert detect_partial_target(image, 9, 6, MARKERS) is None
    true = true_corners(PARTIAL[0], "perfect", 0, ge.COMPLETE_IMAGE).reshape(14, 9, 2)
    hidden = image[:, : int(true[5].min(axis=0)[0])]
    assert detect_partial_target(hidden, 14, 9, MARKERS) is None
    assert detect_partial_target(np.full((480, 640), 128, np.uint8), 14, 9, MARKERS) is None


def test_other_targets_have_no_dots(examples):
    image = ge.read_image(get_file_list(examples("chessboard_640x480")[0], [".png"])[0])
    assert find_dots(image, 9, 6) is None


def test_valid_dots():
    assert are_valid_dots(MARKERS)
    assert not are_valid_dots(set())
    assert not are_valid_dots({(1, 1), (1, 2)})
    assert not are_valid_dots({(1, 1), (2, 2), (3, 3)})
    assert not are_valid_dots({(1, 1), (1, 2), (1, 5)})


def test_only_common_points():
    points = np.arange(15.0).reshape(5, 3)
    first, second = np.ones((5, 1, 2)), np.ones((5, 1, 2))
    first[0], second[3] = np.nan, np.nan
    o, a, b = visible_points(points, first, second)
    assert o.tolist() == points[[1, 2, 4]].tolist()
    assert len(a) == len(b) == 3


def test_error_ignores_hidden_points():
    features = [np.zeros((4, 1, 2)), np.zeros((4, 1, 2))]
    features[1][:3] = np.nan
    projected = [np.zeros((4, 1, 2)) + [3, 4], np.zeros((4, 1, 2)) + [6, 8]]
    r_error, r_error_p, rms = calculate_error([features, []], [projected, []], [[], []], 1, False)
    assert np.allclose(r_error[0], [5, 10])
    assert np.isnan(r_error_p[0][1]).sum() == 3
    # every visible point has the same weight
    assert rms[0] == pytest.approx(np.sqrt((4 * 25 + 100) / 5))
