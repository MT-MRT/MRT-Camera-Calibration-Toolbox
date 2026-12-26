import datetime
import logging
import math

import cv2
import numpy as np

from toolboxClass.calibration_functions import (
    calculate_error,
    calculate_projection,
    run_clustering_calibration,
)
from toolboxClass.fixed_functions import fixed_by_flags
from toolboxClass.miscTools.time_tools import chronometer
from toolboxClass.miscTools.widgets import set_text
from toolboxClass.partial_functions import visible_points

logging.basicConfig(level=logging.ERROR)


class CalibrationCancelled(Exception):
    """The popup was closed during the calibration."""


class Mixin:
    def play(self):
        """Function to calibrate, the buttons are disabled meanwhile."""
        self.btn_calibrate.setEnabled(False)
        try:
            self.run_calibration()
        except CalibrationCancelled:
            # the previous results are kept
            logging.info("Calibration cancelled")
        except cv2.error as e:
            logging.error("%s: %s", self._("Calibration fails"), e)
            self.reset_camera_parameters()
            self.reset_error()
            self.updateCameraParametersGUI()
            self.loadBarError([0, 1])
            self.enable_export(False, False)
            # show the error for both calibration methods
            self.label_msg[1].setText(self._("Calibration fails"))
            self.label_status_l[4][1].setText("\u2718")
        finally:
            self.btn_calibrate.setEnabled(True)

    def update_or_cancel(self):
        """Function to update the GUI while calibrating, stops when the popup was closed."""
        if not self.update_popup():
            raise CalibrationCancelled

    def run_calibration(self):
        """Function to calibrate with the selected method and update the GUI."""
        self.set_progress(0)
        self.reset_status()
        self.update_or_cancel()

        self.imgpoints = [[], []]
        self.objpoints = []

        for j in range(self.n_cameras):
            for feature in self.detected_features[j]:
                self.imgpoints[j].append(feature)
                if j == 0:
                    self.objpoints.append(self.object_pattern)

        flags_parameters = (
            int(self.p_intrinsics_guess.get()) * cv2.CALIB_USE_INTRINSIC_GUESS
            + int(self.p_fix_point.get()) * cv2.CALIB_FIX_PRINCIPAL_POINT
            + int(self.p_fix_ratio.get()) * cv2.CALIB_FIX_ASPECT_RATIO
            + int(self.p_zero_tangent_distance.get()) * cv2.CALIB_ZERO_TANGENT_DIST
            + int(self.p_fix_k1.get()) * cv2.CALIB_FIX_K1
            + int(self.p_fix_k2.get()) * cv2.CALIB_FIX_K2
            + int(self.p_fix_k3.get()) * cv2.CALIB_FIX_K3
        )

        fixed = self.get_fixed_values()
        logging.debug("%s", self.how_to_calibrate.get())
        if self.how_to_calibrate.get() == self._("Calculate from images"):
            c_r = 0
            c_k = 0

            b_continue = fixed is not None
            try:
                c_r = self.c_r.get()
                if c_r < 3:
                    self.label_msg[1].setText(self._("R parameter must be greater than two"))
                    b_continue = False
                elif c_r > self.n_total.get():
                    self.label_msg[1].setText(self._("R parameter must be smaller or equal than n"))
                    b_continue = False
                else:
                    self.label_msg[1].setText("")
            except ValueError:
                self.label_msg[1].setText(self._("R parameter can not be empty"))
                b_continue = False
            try:
                c_k = self.c_k.get()
                if c_k < 1:
                    self.label_msg[0].setText(self._("K parameter must be greater than zero"))
                    b_continue = False
                else:
                    self.label_msg[0].setText("")
            except ValueError:
                self.label_msg[0].setText(self._("K parameter can not be empty"))
                b_continue = False
            if not b_continue:
                return

            # n, number of all images
            max_k = math.comb(self.n_total.get(), c_r)
            k = min(c_k, max_k)

            if k < c_k:
                self.c_k.set(int(k))
                self.label_msg[1].setText(
                    self._("Number of groups changed from ")
                    + self._("%d to %d (maximum possible)") % (c_k, k)
                )
                self.update_or_cancel()  # for updating while running other process

            def clustering_progress(counter, total_k, c_percent, elapsed_time):
                self.set_progress(c_percent)
                t_left_minutes, t_left_seconds = divmod(elapsed_time * (1 / c_percent - 1), 60)
                if t_left_minutes != 0:
                    self.lb_time.setText(
                        self._("Estimated time left: %d minutes and %d seconds")
                        % (max(t_left_minutes, 0), max(t_left_seconds, 0))
                    )
                else:
                    self.lb_time.setText(
                        self._("Estimated time left: %d seconds") % (max(t_left_seconds, 0))
                    )
                self.update_or_cancel()

            result, k = run_clustering_calibration(
                self.objpoints,
                self.imgpoints,
                self.size,
                self.n_cameras,
                self.m_stereo,
                flags_parameters,
                self.n_total.get(),
                c_r,
                c_k,
                progress_callback=clustering_progress,
                fixed=fixed,
            )

            self.label_status[1][1].setText("\u2714")
            if result["success"]:
                self.label_status[1][2].setText("%0.5f" % result["elapsed_time_1"])
            self.lb_time.setText("")

            if result["success"]:
                self.camera_matrix = result["camera_matrix"]
                self.dev_camera_matrix = result["dev_camera_matrix"]
                self.dist_coefs = result["dist_coefs"]
                self.dev_dist_coefs = result["dev_dist_coefs"]
                self.R_stereo = result["R_stereo"]
                self.T_stereo = result["T_stereo"]
                self.fx_array = result["fx_array"]
                self.fy_array = result["fy_array"]
                self.cx_array = result["cx_array"]
                self.cy_array = result["cy_array"]
                self.k1_array = result["k1_array"]
                self.k2_array = result["k2_array"]
                self.k3_array = result["k3_array"]
                self.k4_array = result["k4_array"]
                self.k5_array = result["k5_array"]
                self.R_array = result["R_array"]
                self.T_array = result["T_array"]
                self.RMS_array = result["RMS_array"]
                self.samples = result["samples"]
                # the samples refer to the current images, keep their names
                # because images can be deleted or added later
                self.samples_paths = [list(p) for p in self.paths]
                # the options are the same for both cameras
                names = fixed_by_flags(flags_parameters)
                self.fixed_names = [names | set(f) for f in fixed]
                self.fixed_extrinsics = False
            else:
                self.reset_camera_parameters()

            elapsed_time_1 = result.get("elapsed_time_1", 0)
            time_play = chronometer()

            # Time for averaging step (now included in clustering result)
            averaging_time = time_play.gettime()
            self.label_status[2][1].setText("\u2714")
            self.label_status[2][2].setText("%0.5f" % averaging_time)

            if np.any(self.camera_matrix[:, 0, 0] == 1):
                self.reset_camera_parameters()
                self.reset_error()
            else:
                logging.debug(self._("Correct!"))
                # Camera projections
                self.calculate_projection()
                elapsed_time_3 = time_play.gettime()
                self.label_status[3][1].setText("\u2714")
                self.label_status[3][2].setText("%0.5f" % elapsed_time_3)
                # Calculate RMS error
                self.calculate_error()

                elapsed_time_4 = time_play.gettime()
                self.label_status[4][1].setText("\u2714")
                self.label_status[4][2].setText("%0.5f" % (elapsed_time_4 - elapsed_time_3))
                self.label_status[5][2].setText("%0.5f" % (elapsed_time_1 + elapsed_time_4))
                self.remember_calibration(len(self.samples), c_r)
                # enable export parameters buttons
                self.enable_export(True, True)
                for e in self.rms:
                    if e == float("inf") or e == float("-inf"):
                        logging.warning(self._("Error is too high"))
                        # mark X for step 3 and 4
                        self.label_status[4][1].setText("\u2718")
                        self.label_status[4][1].setText("\u2718")
                        self.reset_camera_parameters()
                        self.reset_error()
                        # disable export parameters button
                        self.enable_export(False, False)
                        break

        elif self.how_to_calibrate.get() == self._("Load from file"):
            b_continue = True
            for j in range(2 * (self.n_cameras - 1) + 1):
                if ".txt" not in self.l_load_files[j].text():
                    if j == 2:
                        set_text(self.l_load_files[j], self._("Missing Extrinsics"), "green")
                        self.label_status_l[3][1].setText("\u2718")
                        if b_continue:
                            # TODO: Adjust for different sizes in Load mode
                            points = [
                                visible_points(*p) for p in zip(self.objpoints, *self.imgpoints)
                            ]
                            width = max(self.size[0][1], self.size[1][1])
                            height = max(self.size[0][0], self.size[1][0])
                            (
                                rms,
                                self.camera_matrix[0],
                                self.dist_coefs[0],
                                self.camera_matrix[1],
                                self.dist_coefs[1],
                                R,
                                T,
                                _,
                                _,
                            ) = cv2.stereoCalibrate(
                                [p[0] for p in points],
                                [p[1] for p in points],
                                [p[2] for p in points],
                                self.camera_matrix[0],
                                self.dist_coefs[0],
                                self.camera_matrix[1],
                                self.dist_coefs[1],
                                (width, height),
                                flags=cv2.CALIB_FIX_INTRINSIC + flags_parameters,
                            )
                            if rms != 0:
                                self.R_stereo = R
                                self.T_stereo = T
                                self.fixed_extrinsics = False
                                self.label_status_l[3][0].setText(
                                    self._("3. Calculating Extrinsics")
                                )
                                self.label_status_l[3][1].setText("\u2714")
                            else:
                                logging.error(self._("Calibration fails"))
                                b_continue = False
                                self.label_status_l[j + 1][1].setText("\u2718")
                                self.label_status_l[4][1].setText("\u2718")
                    else:
                        set_text(self.l_load_files[j], self._("File missing, please add"), "red")
                        b_continue = False
                        self.label_status_l[j + 1][1].setText("\u2718")
                        self.label_status_l[4][1].setText("\u2718")

            # without all files there are no new results
            if not b_continue:
                return

            for i in range(self.n_cameras):
                # Fx is zero only when reset
                if self.camera_matrix[i][0][0] == 0:
                    logging.debug(self._("Data for camera %s not available"), i + 1)
                    self.reset_camera_parameters()
                    self.reset_error()
                    break
                if i == self.n_cameras - 1:
                    logging.debug("Correct!")
                    # Camera projections
                    self.calculate_projection()
                    # Calculate RMS error
                    self.calculate_error()
                    self.remember_calibration()
                    # enable export parameters button, there are no
                    # results per calibration for loaded parameters
                    self.enable_export(True, False)

            for e in self.rms:
                if e == float("inf") or e == float("-inf"):
                    logging.warning(self._("Error is too high"))
                    self.reset_camera_parameters()
                    self.reset_error()
                    self.label_status_l[4][1].setText("\u2718")
                    # disable export parameters button
                    self.enable_export(False, False)
                    break
                else:
                    self.label_status_l[4][1].setText("\u2714")

        self.update = True  # Update bool activated

        self.updateCameraParametersGUI()
        self.loadBarError([0, 1])

    def remember_calibration(self, n_groups=0, group_size=0):
        """Function to keep the settings of the results, they can be changed afterwards.

        Args:
            n_groups: Number of the averaged groups, 0 for loaded parameters.
            group_size: Number of images in each group.
        """
        options = [
            (self.p_intrinsics_guess, self._("Use intrinsics guess")),
            (self.p_fix_point, self._("Fix principal point")),
            (self.p_fix_ratio, self._("Fix aspect ratio")),
            (self.p_zero_tangent_distance, self._("Set zero tangent distance (p1 = p2 = 0)")),
            (self.p_fix_k1, self._("Fix k1")),
            (self.p_fix_k2, self._("Fix k2")),
            (self.p_fix_k3, self._("Fix k3")),
        ]
        self.calibration_info = {
            "date": datetime.datetime.now(),
            "n_images": self.n_total.get(),
            "n_groups": n_groups,
            "group_size": group_size,
            "options": [text for variable, text in options if variable.get()],
        }

    def get_fixed_values(self):
        """Function to get the fixed intrinsic parameters of each camera.

        Returns:
            list or None: Dictionary with the names and values for each camera, None if a value
                is missing or invalid.
        """
        fixed = [{}, {}]
        for j in range(self.n_cameras):
            for group, variable in self.fix_group[j].items():
                if not variable.get():
                    continue
                for name in group:
                    try:
                        value = self.fixed_values[j][name].get()
                    except ValueError:
                        value = None
                    height, width = self.size[j]
                    limits = {
                        "fx": (1, np.inf),
                        "fy": (1, np.inf),
                        "cx": (0, width - 1),
                        "cy": (0, height - 1),
                    }
                    low, high = limits.get(name, (-np.inf, np.inf))
                    if value is None or not low <= value <= high:
                        self.label_fixed.setText(
                            self._("Camera %d: the value of %s is missing or invalid")
                            % (j + 1, name)
                        )
                        return None
                    fixed[j][name] = value
        self.label_fixed.setText("")
        return fixed

    def calculate_projection(self, r=None, t=None):
        """Function to calculate projections for all cameras."""
        self.projected, self.projected_stereo = calculate_projection(
            self.objpoints,
            self.imgpoints,
            self.camera_matrix,
            self.dist_coefs,
            self.n_cameras,
            self.m_stereo,
            self.R_stereo,
            self.T_stereo,
            r=r,
            t=t,
        )

    def calculate_error(self):
        """Function to calculate reprojection errors with GUI progress updates."""

        def progress_callback(c_percent):
            self.set_progress(c_percent)
            # can not be cancelled, the parameters are already replaced
            self.update_popup(user_input=False)

        self.r_error, self.r_error_p, self.rms = calculate_error(
            self.imgpoints,
            self.projected,
            self.projected_stereo,
            self.n_cameras,
            self.m_stereo,
            progress_callback=progress_callback,
        )
