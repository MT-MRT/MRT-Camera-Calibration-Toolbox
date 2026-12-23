"""Tests of the calibration without GUI, using ideal feature positions."""
import math

import cv2
import generate_examples as ge
import numpy as np
import pytest
from toolboxClass.calibration_functions import run_clustering_calibration


def features(name, n, noise=.3):
    """Return object points, noisy image points and image sizes."""
    d = ge.DATASETS[name]
    p = ge.feature_points(d)
    objp = np.column_stack([p, np.zeros(len(p))]).astype(np.float32)
    rng = np.random.default_rng(0)
    imgpoints, size = [[], []], [None, None]
    for j, camera in enumerate(d.cameras):
        size[j] = camera.size[::-1]
        for r, t in ge.poses(name, 'perfect', n):
            q, _ = cv2.projectPoints(objp, *ge.camera_pose(r, t, j),
                                     ge.camera_matrix(camera), np.zeros(5))
            q += rng.normal(0, noise, q.shape)
            imgpoints[j].append(q.astype(np.float32))
    return [objp] * n, imgpoints, size


def run(name, n, r, k, flags=0, noise=.3, **kwargs):
    objpoints, imgpoints, size = features(name, n, noise)
    n_cameras = len(ge.DATASETS[name].cameras)
    return run_clustering_calibration(
        objpoints, imgpoints, size, n_cameras, n_cameras == 2, flags,
        n, r, k, **kwargs)[0]


def test_clustering_random_groups():
    result = run('chessboard_640x480', 8, 5, 6)
    assert len(result['samples']) == len(result['RMS_array']) >= 6
    assert len(set(map(tuple, result['samples']))) == len(result['samples'])


@pytest.mark.xfail(strict=True, reason='IndexError')
@pytest.mark.parametrize('n, r, k', [(6, 5, 6), (6, 3, 20), (6, 3, 1000)])
def test_clustering_all_combinations(n, r, k):
    progress = []
    result = run('chessboard_640x480', n, r, k,
                 progress_callback=lambda c, k, p, t: progress.append(p))
    samples = list(map(tuple, result['samples']))
    # the worst quarter of the calibrations is not used
    assert .7 * math.comb(n, r) <= len(samples) <= math.comb(n, r)
    assert len(set(samples)) == len(samples)
    assert len(progress) == math.comb(n, r)
    assert 0 < min(progress) and max(progress) <= 1


@pytest.mark.xfail(strict=True, reason='identity matrix used as guess')
@pytest.mark.parametrize('name', ['chessboard_640x480', 'chessboard_1280x720',
                                  'stereo_640x480_320x240'])
@pytest.mark.parametrize('extra', [0, cv2.CALIB_FIX_ASPECT_RATIO])
def test_intrinsics_guess(name, extra):
    result = run(name, 8, 8, 1, cv2.CALIB_USE_INTRINSIC_GUESS + extra,
                 noise=.05)
    for j, camera in enumerate(ge.DATASETS[name].cameras):
        error = result['camera_matrix'][j] - ge.camera_matrix(camera)
        assert np.abs(error).max() < .02 * camera.fx


@pytest.mark.xfail(strict=True, reason='identity matrix used as guess')
def test_intrinsics_guess_with_fixed_principal_point():
    result = run('chessboard_640x480', 8, 8, 1,
                 cv2.CALIB_USE_INTRINSIC_GUESS + cv2.CALIB_FIX_PRINCIPAL_POINT)
    c = result['camera_matrix'][0]
    assert (c[0, 2], c[1, 2]) == (319.5, 239.5)
    assert abs(c[0, 0] - 700) < 30
