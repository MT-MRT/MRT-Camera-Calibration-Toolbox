"""Tests of the calibration without GUI, using ideal feature positions."""

import math
import os

import cv2
import generate_examples as ge
import numpy as np
import pytest

from toolboxClass.calibration_functions import run_clustering_calibration
from toolboxClass.fixed_functions import (
    GROUPS,
    PARAMETERS,
    fixed_by_flags,
    parameters_from_matrices,
)
from toolboxClass.load_functions import get_file_list


def features(name, n, noise=0.3):
    """Return object points, noisy image points and image sizes."""
    d = ge.DATASETS[name]
    p = ge.feature_points(d)
    objp = np.column_stack([p, np.zeros(len(p))]).astype(np.float32)
    rng = np.random.default_rng(0)
    imgpoints, size = [[], []], [None, None]
    for j, camera in enumerate(d.cameras):
        size[j] = camera.size[::-1]
        for r, t in ge.poses(name, "perfect", n):
            rj, tj = ge.camera_pose(d, r, t, j)
            q, _ = cv2.projectPoints(objp, rj, tj, ge.camera_matrix(camera), np.zeros(5))
            q += rng.normal(0, noise, q.shape)
            imgpoints[j].append(q.astype(np.float32))
    return [objp] * n, imgpoints, size


def run(name, n, r, k, flags=0, noise=0.3, **kwargs):
    objpoints, imgpoints, size = features(name, n, noise)
    n_cameras = len(ge.DATASETS[name].cameras)
    return run_clustering_calibration(
        objpoints, imgpoints, size, n_cameras, n_cameras == 2, flags, n, r, k, **kwargs
    )[0]


def test_clustering_random_groups():
    result = run("chessboard_640x480", 8, 5, 6)
    assert len(result["samples"]) == len(result["RMS_array"]) >= 6
    assert len(set(map(tuple, result["samples"]))) == len(result["samples"])


@pytest.mark.parametrize("n, r, k", [(6, 5, 6), (6, 3, 20), (6, 3, 1000)])
def test_clustering_all_combinations(n, r, k):
    progress = []
    result = run(
        "chessboard_640x480", n, r, k, progress_callback=lambda c, k, p, t: progress.append(p)
    )
    samples = list(map(tuple, result["samples"]))
    # only the calibrations up to the 75th percentile of the error are used
    assert len(samples) == int(0.75 * (math.comb(n, r) - 1)) + 1
    assert len(set(samples)) == len(samples)
    assert len(progress) == math.comb(n, r)
    assert 0 < min(progress) and max(progress) <= 1


@pytest.mark.parametrize(
    "name", ["chessboard_640x480", "chessboard_1280x720", "stereo_640x480_320x240"]
)
@pytest.mark.parametrize("extra", [0, cv2.CALIB_FIX_ASPECT_RATIO])
def test_intrinsics_guess(name, extra):
    result = run(name, 8, 8, 1, cv2.CALIB_USE_INTRINSIC_GUESS + extra)
    # OpenCV estimates good start values for planar targets by itself, both
    # ways have to find the same optimum
    expected = run(name, 8, 8, 1, extra)
    assert np.allclose(result["camera_matrix"], expected["camera_matrix"], atol=0.5)
    assert np.allclose(result["T_stereo"], expected["T_stereo"], atol=0.5)
    assert abs(result["RMS_array"][0] - expected["RMS_array"][0]) < 1e-3


def test_intrinsics_guess_with_fixed_principal_point():
    result = run(
        "chessboard_640x480", 8, 8, 1, cv2.CALIB_USE_INTRINSIC_GUESS + cv2.CALIB_FIX_PRINCIPAL_POINT
    )
    c = result["camera_matrix"][0]
    assert (c[0, 2], c[1, 2]) == (319.5, 239.5)
    assert abs(c[0, 0] - 700) < 30


DISTORTED = {"k1": 0.01, "k2": -0.02, "p1": 0.001, "p2": -0.002, "k3": 0.03}


def values(result, camera):
    return parameters_from_matrices(result["camera_matrix"][camera], result["dist_coefs"][camera])


@pytest.mark.parametrize("group", list(GROUPS))
@pytest.mark.parametrize("flags", [0, cv2.CALIB_USE_INTRINSIC_GUESS + cv2.CALIB_ZERO_TANGENT_DIST])
def test_fixed_group(group, flags):
    start = {"fx": 690.0, "fy": 710.0, "cx": 330.0, "cy": 230.0, **DISTORTED}
    fixed = {name: start[name] for name in group}
    result = run("chessboard_640x480", 8, 6, 3, flags, fixed=(fixed, {}))
    found = values(result, 0)
    for name in PARAMETERS:
        if name in fixed:
            assert found[name] == pytest.approx(start[name], abs=1e-9)
        elif name not in ("p1", "p2") or not flags:
            # all other ones are optimized
            assert found[name] not in (0, start[name])


def test_fixed_values_improve_the_result():
    """The distortion is unknown for few images, the true values help."""
    name = "chessboard_640x480"
    camera = ge.DATASETS[name].cameras[0]
    true = parameters_from_matrices(ge.camera_matrix(camera), np.zeros(5))
    fixed = {n: v for n, v in true.items() if n not in ("fx", "fy")}
    errors = []
    for f in ({}, fixed):
        # the same groups of images for both
        np.random.seed(0)
        result = run(name, 30, 4, 100, noise=1, fixed=(f, {}))
        errors.append(np.abs(result["fx_array"][0] - camera.fx).mean())
    assert errors[1] < 0.9 * errors[0]


STEREO_NAMES = ["stereo_radon_converging", "stereo_640x480_320x240"]


@pytest.mark.parametrize("name", STEREO_NAMES)
@pytest.mark.parametrize("cameras", [(0,), (1,), (0, 1)])
def test_only_extrinsics(name, cameras):
    """All parameters of one or both cameras are fixed."""
    d = ge.DATASETS[name]
    true = [parameters_from_matrices(ge.camera_matrix(c), np.zeros(5)) for c in d.cameras]
    fixed = [true[j] if j in cameras else {} for j in range(2)]
    result = run(name, 8, 6, 3, fixed=fixed)
    for j in cameras:
        # the smaller image is moved during the calibration
        assert values(result, j) == pytest.approx(true[j], abs=1e-9)
    for j in {0, 1} - set(cameras):
        assert abs(values(result, j)["fx"] - true[j]["fx"]) < 15
        assert values(result, j)["k1"] != 0
    assert np.allclose(result["R_stereo"], d.stereo.R, atol=0.02)
    assert np.allclose(result["T_stereo"], d.stereo.T, atol=8)
    assert result["RMS_array"].max() < 1


@pytest.mark.parametrize("name", STEREO_NAMES)
def test_same_parameters_of_both_cameras(name):
    """The other parameters are optimized together with the extrinsics."""
    d = ge.DATASETS[name]
    fixed = [{"cx": 300.0 / (j + 1), "cy": 230.0 / (j + 1), "k3": 0.0} for j in range(2)]
    fixed = [f if d.cameras[1].size[0] == 320 else {**f, "cx": 310.0} for f in fixed]
    result = run(name, 8, 8, 1, fixed=fixed)
    for j in range(2):
        found = values(result, j)
        assert {n: found[n] for n in fixed[j]} == pytest.approx(fixed[j], abs=1e-9)
        assert found["k1"] != 0 and abs(found["fx"] / d.cameras[j].fx - 1) < 0.15


def test_fixed_aspect_ratio_with_fixed_focal_length():
    fixed = {"fx": 690.0, "fy": 710.0}
    result = run("chessboard_640x480", 8, 8, 1, cv2.CALIB_FIX_ASPECT_RATIO, fixed=(fixed, {}))
    assert values(result, 0)["fx"] == 690 and values(result, 0)["fy"] == 710


def test_fixed_by_flags():
    assert fixed_by_flags(cv2.CALIB_USE_INTRINSIC_GUESS + cv2.CALIB_FIX_ASPECT_RATIO) == set()
    flags = cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_FIX_K1 + cv2.CALIB_FIX_PRINCIPAL_POINT
    assert fixed_by_flags(flags) == {"p1", "p2", "k1", "cx", "cy"}


@pytest.mark.parametrize("smaller", [0, 1])
def test_principal_points_of_every_calibration(smaller):
    name = "stereo_640x480_320x240"
    objpoints, imgpoints, size = features(name, 8, noise=0.05)
    cameras = list(ge.DATASETS[name].cameras)
    if smaller == 0:
        imgpoints, size, cameras = imgpoints[::-1], size[::-1], cameras[::-1]
    result, _ = run_clustering_calibration(objpoints, imgpoints, size, 2, True, 0, 8, 6, 3)
    for j, camera in enumerate(cameras):
        c = result["camera_matrix"][j]
        true = ge.camera_matrix(camera)
        assert np.allclose(result["cx_array"][j], true[0, 2], atol=8)
        assert np.allclose(result["cy_array"][j], true[1, 2], atol=8)
        assert np.isclose(np.mean(result["cx_array"][j]), c[0, 2])
        assert np.isclose(np.mean(result["cy_array"][j]), c[1, 2])


@pytest.mark.parametrize(
    "names",
    [
        ["a.png", "b.png", "c.png", "d.png"],
        ["img.png", "img1.png", "img2.png", "img10.png"],
        ["set1_2.png", "set1_10.png", "set2_1.png"],
    ],
)
def test_file_order(monkeypatch, names):
    monkeypatch.setattr(os, "listdir", lambda path: names[::-1])
    assert [os.path.basename(f) for f in get_file_list("x", [".png"])] == names
