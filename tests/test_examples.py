"""Calibrate the example images and compare with the true parameters."""
import cv2
import generate_examples as ge
import numpy as np
import pytest
from toolboxClass.calibration_functions import (calculate_error,
                                                calculate_projection,
                                                run_clustering_calibration)
from toolboxClass.load_functions import detect_features, get_file_list
from toolboxClass.pattern_functions import (create_asymmetric_grid_pattern,
                                            create_chessboard_pattern)

MONO = [n for n, d in ge.DATASETS.items() if len(d.cameras) == 1]
STEREO = [n for n, d in ge.DATASETS.items() if len(d.cameras) == 2]


def calibrate(name, folders):
    """Return the calibration result, object points and image points."""
    d = ge.DATASETS[name]
    create = create_asymmetric_grid_pattern \
        if d.pattern == 'Asymmetric Grid' else create_chessboard_pattern
    objp = create(d.width, d.height, d.distance)
    imgpoints, size = [[], []], [None, None]
    for j, folder in enumerate(folders):
        for path in get_file_list(folder, ['.png']):
            image = cv2.imread(path, 0)
            size[j] = image.shape
            found, features = detect_features(
                image, d.pattern, d.height, d.width,
                is_chessboard=d.pattern == 'Chessboard',
                is_asymmetric=d.pattern == 'Asymmetric Grid',
                is_symmetric=d.pattern == 'Symmetric Grid')
            assert found, path
            imgpoints[j].append(features)
    n = len(imgpoints[0])
    assert n == ge.N_IMAGES
    result, _ = run_clustering_calibration(
        [objp] * n, imgpoints, size, len(folders), len(folders) == 2, 0,
        n, n, 1)
    return result, [objp] * n, imgpoints


def check_intrinsics(result, name, quality):
    tolerance = .01 if quality == 'perfect' else .03
    for j, camera in enumerate(ge.DATASETS[name].cameras):
        true = ge.camera_matrix(camera)
        # focal length and principal point relative to the focal length
        error = np.abs(result['camera_matrix'][j] - true) / camera.fx
        assert error.max() < tolerance
    assert result['RMS_array'][0] < .5


@pytest.mark.parametrize('quality', ge.QUALITIES)
@pytest.mark.parametrize('name', MONO)
def test_mono(examples, name, quality):
    result, _, _ = calibrate(name, examples(name, quality))
    check_intrinsics(result, name, quality)


@pytest.mark.parametrize('quality', ge.QUALITIES)
@pytest.mark.parametrize('name', STEREO)
def test_stereo(examples, name, quality):
    result, _, _ = calibrate(name, examples(name, quality))
    check_intrinsics(result, name, quality)
    # The object points of the toolbox are a rotated and mirrored version of
    # the target, the transformation between the cameras is not affected.
    assert np.abs(result['R_stereo'] - ge.STEREO_R).max() < .02
    assert np.abs(result['T_stereo'] - ge.STEREO_T).max() < 8


@pytest.mark.xfail(strict=True, reason='solvePnPRansac returns wrong poses')
@pytest.mark.parametrize('quality', ge.QUALITIES)
@pytest.mark.parametrize('name', ['asymmetric_640x480', 'symmetric_800x600'])
def test_reported_error(examples, name, quality):
    result, objpoints, imgpoints = calibrate(name, examples(name, quality))
    projected, projected_stereo = calculate_projection(
        objpoints, imgpoints, result['camera_matrix'], result['dist_coefs'],
        1, False, None, None)
    _, _, rms = calculate_error(imgpoints, projected, projected_stereo,
                                1, False)
    # one calibration with all images, must be the error of the optimization
    assert abs(rms[0] - result['RMS_array'][0]) < .05


def test_images_are_reproducible(tmp_path):
    name = 'chessboard_640x480'
    for quality in ge.QUALITIES:
        a = ge.generate(name, quality, str(tmp_path / 'a'))[0]
        b = ge.generate(name, quality, str(tmp_path / 'b'))[0]
        assert np.array_equal(cv2.imread(a + '/img_00.png'),
                              cv2.imread(b + '/img_00.png'))
