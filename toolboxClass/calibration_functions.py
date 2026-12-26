import logging
import math

import cv2
import numpy as np

from toolboxClass.fixed_functions import PARAMETERS, fixed_flags, set_fixed_values
from toolboxClass.miscTools.misc_tools import (
    get_all_combinations,
    get_indices_to_average,
    get_one_combination,
)
from toolboxClass.miscTools.quaternions import averageMatrix
from toolboxClass.partial_functions import visible_points

logging.basicConfig(level=logging.ERROR)

# end of the optimization with start values, which can be far away from the result
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-9)


def guess_camera_matrix(size, image_size):
    """Create an initial camera matrix for CALIB_USE_INTRINSIC_GUESS.

    Args:
        size: Size (h, w) of the camera image.
        image_size: Size (h, w) used for the calibration, the camera image
                    is centered in it.

    Returns:
        numpy.ndarray: Camera matrix with the principal point in the image
                       center and the longer image side as focal length.
    """
    f = max(size)
    return np.array(
        [[f, 0, (image_size[1] - 1) / 2], [0, f, (image_size[0] - 1) / 2], [0, 0, 1]],
        dtype=np.float32,
    )


def calibrate_camera(op, ip, size, image_size, offset, flags, fixed):
    """Calibrate one camera with start values, used for guessed and fixed parameters.

    Args:
        op, ip: Object and image points of each image.
        size: Size (h, w) of the camera image.
        image_size: Size (h, w) used for the calibration.
        offset: Position (x, y) of the camera image in the image used for the calibration.
        flags: OpenCV calibration flags.
        fixed: Dictionary with the fixed parameters.

    Returns:
        tuple: (rms, camera_matrix, dist_coefs)
    """
    c, d = set_fixed_values(guess_camera_matrix(size, image_size), np.zeros((5, 1)), fixed, offset)
    return cv2.calibrateCamera(
        op, ip, image_size[::-1], c, d, flags=fixed_flags(fixed, flags), criteria=CRITERIA
    )[:3]


def run_single_calibration(
    objpoints,
    imgpoints,
    size,
    n_cameras,
    m_stereo,
    flags_parameters,
    sample_indices,
    fixed=({}, {}),
):
    """Run a single calibration (mono or stereo) on a sample of images.

    Args:
        objpoints: Object points for all images.
        imgpoints: Image points per camera [cam0_points, cam1_points].
        size: Image sizes per camera [(h, w), (h, w)].
        n_cameras: Number of cameras (1 or 2).
        m_stereo: Whether stereo mode is enabled.
        flags_parameters: OpenCV calibration flags.
        sample_indices: Indices of images to use for this calibration.
        fixed: Dictionary with the names and values of the fixed parameters per camera.

    Returns:
        tuple: (rms, camera_matrices, dist_coefs, R, T) or None on failure.
               camera_matrices and dist_coefs are lists of length n_cameras.
    """
    use_guess = flags_parameters & cv2.CALIB_USE_INTRINSIC_GUESS
    if not m_stereo:
        op, ip = zip(*[visible_points(objpoints[i], imgpoints[0][i]) for i in sample_indices])
        if use_guess or fixed[0]:
            rms, c, d = calibrate_camera(
                op, ip, size[0], size[0], (0, 0), flags_parameters, fixed[0]
            )
        else:
            rms, c, d, _, _ = cv2.calibrateCamera(
                op,
                ip,
                size[0][::-1],
                np.eye(3, dtype=np.float32),
                np.zeros((5, 1), dtype=np.float32),
                flags=flags_parameters,
            )
        return rms, [c], [d], None, None

    height = max(size[0][0], size[1][0])
    width = max(size[0][1], size[1][1])
    offsets = [(0, 0), (0, 0)]
    if size[0] != size[1]:
        logging.debug("Different camera resolution")
        # the smaller image is centered in the larger one
        (h_min, w_min), (h_max, w_max) = min(size), max(size)
        offsets[size.index(min(size))] = ((w_max - w_min) / 2, (h_max - h_min) / 2)
    imgpoints = [
        [p + np.array([offset], np.float32) for p in points] if any(offset) else points
        for points, offset in zip(imgpoints, offsets)
    ]
    # only the points seen by both cameras
    op, ip_0, ip_1 = zip(
        *[visible_points(objpoints[i], imgpoints[0][i], imgpoints[1][i]) for i in sample_indices]
    )
    c = [np.eye(3, dtype=np.float32) for _ in range(2)]
    d = [np.zeros((5, 1), dtype=np.float32) for _ in range(2)]
    # OpenCV can only fix the same parameters of both cameras
    same = set(fixed[0]) == set(fixed[1])
    if use_guess or any(fixed):
        # the stereo optimization stops too early with a rough guess, so
        # improve it for each camera first (default without this flag)
        for j in range(2):
            # with all points of this camera when it is the final result
            points = (
                [(o, p) for o, p in zip(op, (ip_0, ip_1)[j])]
                if same
                else [visible_points(objpoints[i], imgpoints[j][i]) for i in sample_indices]
            )
            _, c[j], d[j] = calibrate_camera(
                *zip(*points), size[j], (height, width), offsets[j], flags_parameters, fixed[j]
            )
    if not same or len(fixed[0]) == len(PARAMETERS):
        # only the rotation and translation between the cameras
        flags = cv2.CALIB_FIX_INTRINSIC
    else:
        flags = fixed_flags(fixed[0], flags_parameters)
    rms, c_0, d_0, c_1, d_1, R, T, _, _ = cv2.stereoCalibrate(
        op, ip_0, ip_1, c[0], d[0], c[1], d[1], (width, height), flags=flags
    )
    return rms, [c_0, c_1], [d_0, d_1], R, T


def run_clustering_calibration(
    objpoints,
    imgpoints,
    size,
    n_cameras,
    m_stereo,
    flags_parameters,
    n_total,
    c_r,
    c_k,
    progress_callback=None,
    fixed=({}, {}),
):
    """Run clustering-based calibration with multiple subsamples.

    Args:
        objpoints: Object points for all images.
        imgpoints: Image points per camera.
        size: Image sizes per camera.
        n_cameras: Number of cameras.
        m_stereo: Whether stereo mode is enabled.
        flags_parameters: OpenCV calibration flags.
        n_total: Total number of images.
        c_r: Number of elements per group.
        c_k: Number of groups.
        progress_callback: Optional callback(counter, k, elapsed_time)
                           for progress updates.
        fixed: Dictionary with the names and values of the fixed parameters per camera.

    Returns:
        dict: Dictionary containing:
            - camera_matrix, dev_camera_matrix
            - dist_coefs, dev_dist_coefs
            - R_stereo, T_stereo
            - rms
            - fx_array..k5_array (per-camera parameter arrays)
            - R_array, T_array, RMS_array
            - samples
            - success (bool)
    """
    from toolboxClass.miscTools.time_tools import chronometer

    max_k = math.comb(n_total, c_r)
    k = min(c_k, max_k)

    time_play = chronometer()

    C_array = []
    D_array = []
    R_array = []
    T_array = []

    fx_array = [[], []]
    fy_array = [[], []]
    cx_array = [[], []]
    cy_array = [[], []]
    k1_array = [[], []]
    k2_array = [[], []]
    k3_array = [[], []]
    k4_array = [[], []]
    k5_array = [[], []]
    RMS_array = []

    if k == max_k:
        samples = get_all_combinations(n_total, c_r)
    else:
        samples = []

    indices_to_average = None
    counter = 0  # calibrations within the percentile
    n_runs = 0  # all calibrations
    doCalibration = True
    while doCalibration:
        if k != max_k:
            getting_new_sample = True
            while getting_new_sample:
                s = get_one_combination(n_total, c_r)
                if s not in samples:
                    samples.append(s)
                    getting_new_sample = False
        else:
            s = samples[n_runs]

        rms, c, d, R, T = run_single_calibration(
            objpoints, imgpoints, size, n_cameras, m_stereo, flags_parameters, s, fixed
        )

        C_array.append(c)
        D_array.append(d)
        RMS_array.append(rms)
        if m_stereo:
            R_array.append(R)
            T_array.append(T)
        indices_to_average = get_indices_to_average(RMS_array)
        counter = len(indices_to_average)
        n_runs += 1

        c_percent = min(max(counter / k, n_runs / max_k), 1)
        elapsed_time = time_play.gettime()

        if progress_callback:
            progress_callback(counter, k, c_percent, elapsed_time)

        # stop when there are enough good calibrations or when every possible
        # combination was used, repeating one adds no information
        if counter >= k or n_runs >= max_k:
            break

    elapsed_time_1 = time_play.gettime()

    # get arrays according to indices to average
    C_array = np.array(C_array)[indices_to_average]
    D_array = np.array(D_array)[indices_to_average]
    # The images of the smaller camera were centered in the larger size,
    # correct cx and cy of every calibration
    if m_stereo and size[0] != size[1]:
        index_min = size.index(min(size))
        h_max, w_max = size[size.index(max(size))]
        h_min, w_min = size[index_min]
        C_array[:, index_min, 0, 2] -= (w_max - w_min) / 2
        C_array[:, index_min, 1, 2] -= (h_max - h_min) / 2
    for j in range(n_cameras):
        fx_array[j] = C_array[:, j][:, 0][:, 0]
        fy_array[j] = C_array[:, j][:, 1][:, 1]
        cx_array[j] = C_array[:, j][:, 0][:, 2]
        cy_array[j] = C_array[:, j][:, 1][:, 2]
        k1_array[j] = D_array[:, j][:, 0][:, 0]
        k2_array[j] = D_array[:, j][:, 1][:, 0]
        k3_array[j] = D_array[:, j][:, 2][:, 0]
        k4_array[j] = D_array[:, j][:, 3][:, 0]
        k5_array[j] = D_array[:, j][:, 4][:, 0]
    if m_stereo:
        R_array = np.array(R_array)[indices_to_average]
        T_array = np.array(T_array)[indices_to_average]
    RMS_array = np.array(RMS_array)[indices_to_average]
    samples = np.array(samples)[indices_to_average]

    # calculate mean parameters
    result = {"success": False}
    if len(C_array) > 0:
        camera_matrix = np.mean(C_array, axis=0)
        dist_coefs = np.mean(D_array, axis=0)
        dev_camera_matrix = np.std(C_array, axis=0)
        dev_dist_coefs = np.std(D_array, axis=0)
        R_stereo = np.zeros((3, 3), dtype=np.float32)
        T_stereo = np.zeros((3, 1), dtype=np.float32)
        if m_stereo:
            R_stereo = averageMatrix(R_array)
            T_stereo = np.mean(np.array(T_array), axis=0)

        result = {
            "success": True,
            "camera_matrix": camera_matrix,
            "dev_camera_matrix": dev_camera_matrix,
            "dist_coefs": dist_coefs,
            "dev_dist_coefs": dev_dist_coefs,
            "R_stereo": R_stereo,
            "T_stereo": T_stereo,
            "fx_array": fx_array,
            "fy_array": fy_array,
            "cx_array": cx_array,
            "cy_array": cy_array,
            "k1_array": k1_array,
            "k2_array": k2_array,
            "k3_array": k3_array,
            "k4_array": k4_array,
            "k5_array": k5_array,
            "R_array": R_array,
            "T_array": T_array,
            "RMS_array": RMS_array,
            "samples": samples,
            "elapsed_time_1": elapsed_time_1,
        }

    return result, k


def calculate_projection(
    objpoints,
    imgpoints,
    camera_matrix,
    dist_coefs,
    n_cameras,
    m_stereo,
    R_stereo,
    T_stereo,
    r=None,
    t=None,
):
    """Calculate projections for all cameras.

    Args:
        objpoints: Object points for all images.
        imgpoints: Image points per camera.
        camera_matrix: Camera matrices per camera.
        dist_coefs: Distortion coefficients per camera.
        n_cameras: Number of cameras.
        m_stereo: Whether stereo mode is enabled.
        R_stereo: Stereo rotation matrix.
        T_stereo: Stereo translation vector.
        r: Optional rotation vectors.
        t: Optional translation vectors.

    Returns:
        tuple: (projected, projected_stereo)
    """
    if t is None:
        t = []
    if r is None:
        r = []
    op = objpoints
    ip = imgpoints
    c = camera_matrix
    d = dist_coefs

    projected = [[], []]
    projected_stereo = [[], []]

    for j in range(n_cameras):
        projected[j] = []
        projected_stereo[(j + 1) % 2] = []
        for i, _ in enumerate(op):
            if not r:
                # use all points like the calibration, RANSAC can return a
                # wrong pose for flat targets
                _, r1, t1 = cv2.solvePnP(*visible_points(op[i], ip[j][i]), c[j], d[j])
            else:
                r1 = r[i][:]
                t1 = t[i][:]

            imgpoints2, _ = cv2.projectPoints(op[i], r1, t1, c[j], d[j])
            projected[j].append(imgpoints2)

            if m_stereo:
                r1 = cv2.Rodrigues(r1)[0]

                if j == 1:
                    r2 = np.dot(np.linalg.inv(R_stereo), r1)
                    t2 = np.dot(np.linalg.inv(R_stereo), t1) - np.dot(
                        np.linalg.inv(R_stereo), T_stereo
                    )
                else:
                    r2 = np.dot(R_stereo, r1)
                    t2 = np.dot(R_stereo, t1) + T_stereo

                imgpoints2, _ = cv2.projectPoints(op[i], r2, t2, c[(j + 1) % 2], d[(j + 1) % 2])
                projected_stereo[(j + 1) % 2].append(imgpoints2)

    return projected, projected_stereo


def calculate_error(
    imgpoints, projected, projected_stereo, n_cameras, m_stereo, progress_callback=None
):
    """Calculate reprojection errors for all cameras.

    Args:
        imgpoints: Image points per camera.
        projected: Projections per camera.
        projected_stereo: Stereo projections per camera.
        n_cameras: Number of cameras.
        m_stereo: Whether stereo mode is enabled.
        progress_callback: Optional callback(j, i, total) for progress.

    Returns:
        tuple: (r_error, r_error_p, rms) where rms is [rms_cam0, rms_cam1, rms_stereo]
    """
    r_error = [[], []]
    r_error_p = [[], []]
    rms = [0, 0, 0]

    for j in range(n_cameras):
        ip = imgpoints[j]
        r_error_p[j] = []
        r_error[j] = []
        for i, _ in enumerate(ip):
            if m_stereo:
                imgpoints2 = projected_stereo[j][i]
            else:
                imgpoints2 = projected[j][i]
            # NaN for hidden points
            r_error_p[j].append(np.linalg.norm(ip[i] - imgpoints2, axis=2))
            r_error[j].append(np.sqrt(np.nanmean(np.square(r_error_p[j][i]))))

            if progress_callback:
                c_percent = (j * len(ip) + i + 1) / float(n_cameras * len(ip))
                progress_callback(c_percent)

            # update rms when the error for all the images is calculated
            if len(r_error[j]) == len(ip):
                logging.info("Updating RMS for camera %d", j + 1)
                # the images can have a different number of visible points
                rms[j] = np.sqrt(np.nanmean(np.square(r_error_p[j])))
                if j == 1:
                    rms[2] = np.sqrt(np.nanmean(np.square(r_error_p[0] + r_error_p[1])))

    return r_error, r_error_p, rms
