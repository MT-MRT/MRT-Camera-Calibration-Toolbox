"""Tests of the calibration without GUI, using ideal feature positions."""
import math
import os

import cv2
import generate_examples as ge
import numpy as np
import pytest
from toolboxClass.calibration_functions import run_clustering_calibration
from toolboxClass.load_functions import get_file_list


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


@pytest.mark.parametrize('n, r, k', [(6, 5, 6), (6, 3, 20), (6, 3, 1000)])
def test_clustering_all_combinations(n, r, k):
    progress = []
    result = run('chessboard_640x480', n, r, k,
                 progress_callback=lambda c, k, p, t: progress.append(p))
    samples = list(map(tuple, result['samples']))
    # only the calibrations up to the 75th percentile of the error are used
    assert len(samples) == int(.75 * (math.comb(n, r) - 1)) + 1
    assert len(set(samples)) == len(samples)
    assert len(progress) == math.comb(n, r)
    assert 0 < min(progress) and max(progress) <= 1


@pytest.mark.parametrize('name', ['chessboard_640x480', 'chessboard_1280x720',
                                  'stereo_640x480_320x240'])
@pytest.mark.parametrize('extra', [0, cv2.CALIB_FIX_ASPECT_RATIO])
def test_intrinsics_guess(name, extra):
    result = run(name, 8, 8, 1, cv2.CALIB_USE_INTRINSIC_GUESS + extra)
    # OpenCV estimates good start values for planar targets by itself, both
    # ways have to find the same optimum
    expected = run(name, 8, 8, 1, extra)
    assert np.allclose(result['camera_matrix'], expected['camera_matrix'],
                       atol=.5)
    assert np.allclose(result['T_stereo'], expected['T_stereo'], atol=.5)
    assert abs(result['RMS_array'][0] - expected['RMS_array'][0]) < 1e-3


def test_intrinsics_guess_with_fixed_principal_point():
    result = run('chessboard_640x480', 8, 8, 1,
                 cv2.CALIB_USE_INTRINSIC_GUESS + cv2.CALIB_FIX_PRINCIPAL_POINT)
    c = result['camera_matrix'][0]
    assert (c[0, 2], c[1, 2]) == (319.5, 239.5)
    assert abs(c[0, 0] - 700) < 30


@pytest.mark.xfail(strict=True, reason='padding only removed from the mean')
@pytest.mark.parametrize('smaller', [0, 1])
def test_principal_points_of_every_calibration(smaller):
    name = 'stereo_640x480_320x240'
    objpoints, imgpoints, size = features(name, 8, noise=.05)
    cameras = list(ge.DATASETS[name].cameras)
    if smaller == 0:
        imgpoints, size, cameras = imgpoints[::-1], size[::-1], cameras[::-1]
    result, _ = run_clustering_calibration(
        objpoints, imgpoints, size, 2, True, 0, 8, 6, 3)
    for j, camera in enumerate(cameras):
        c = result['camera_matrix'][j]
        true = ge.camera_matrix(camera)
        assert np.allclose(result['cx_array'][j], true[0, 2], atol=8)
        assert np.allclose(result['cy_array'][j], true[1, 2], atol=8)
        assert np.isclose(np.mean(result['cx_array'][j]), c[0, 2])
        assert np.isclose(np.mean(result['cy_array'][j]), c[1, 2])


@pytest.mark.xfail(strict=True, reason='order of the file system used')
@pytest.mark.parametrize('names', [
    ['a.png', 'b.png', 'c.png', 'd.png'],
    ['img.png', 'img1.png', 'img2.png', 'img10.png'],
    ['set1_2.png', 'set1_10.png', 'set2_1.png']])
def test_file_order(monkeypatch, names):
    monkeypatch.setattr(os, 'listdir', lambda path: names[::-1])
    assert [os.path.basename(f) for f in get_file_list('x', ['.png'])] == names
