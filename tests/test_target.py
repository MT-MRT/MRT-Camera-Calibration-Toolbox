"""Detect type and size of the target without any input."""

import cv2
import generate_examples as ge
import numpy as np
import pytest

from toolboxClass.load_functions import get_file_list
from toolboxClass.target_functions import detect_target, most_common_target


@pytest.mark.parametrize("quality", ge.QUALITIES)
@pytest.mark.parametrize("name", list(ge.DATASETS))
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
