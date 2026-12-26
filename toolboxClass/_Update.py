import logging

import numpy as np

from toolboxClass.fixed_functions import MATRIX, parameters_from_matrices
from toolboxClass.miscTools.misc_tools import rotation_to_euler, set_number

logging.basicConfig(level=logging.ERROR)

# shown decimals of the camera matrix, the translation and the Euler angles
PIXEL_DECIMALS = 3
LENGTH_DECIMALS = 3
ANGLE_DECIMALS = 3


class Mixin:
    def updateSelection(self):
        """Function to show the image selected in the data browser."""
        self.zoomhandler = 0
        selection = self.listbox.selected_rows()
        current = self.listbox.currentRow()
        if not selection:
            self.index.set(-1)
        elif current in selection:
            self.index.set(current)
        else:
            # the last clicked image was removed from the selection
            self.index.set(selection[-1])
        if self.r_error[0]:
            self.loadBarError([1])
            self.updateBarError(0)

    def loadImagesBrowser(self):
        """Function to update items in data browser."""
        self.listbox.clear()
        if self.n_total.get() > 0:
            self.listbox.addItems([i.rsplit("/", 1)[1] for i in self.paths[0]])
            if self.index.get() == -1:
                self.index.set(0)
            self.listbox.select_only(self.index.get())

    def updateCameraParametersGUI(self):
        """Function to update all labels with the calculated parameters."""
        if self.n_cameras == 0:
            r_cameras1 = 2
            r_cameras2 = 3
        else:
            r_cameras1 = self.n_cameras
            r_cameras2 = int(self.m_stereo) * 3
        fixed = []
        for j in range(r_cameras1):
            shown = {
                "fx": (self.fx, self.sd_fx),
                "fy": (self.fy, self.sd_fy),
                "cx": (self.cx, self.sd_cx),
                "cy": (self.cy, self.sd_cy),
                "k1": (self.k1, self.sd_k1),
                "k2": (self.k2, self.sd_k2),
                "p1": (self.k3, self.sd_k3),
                "p2": (self.k4, self.sd_k4),
                "k3": (self.k5, self.sd_k5),
            }
            values = parameters_from_matrices(self.camera_matrix[j], self.dist_coefs[j])
            deviations = parameters_from_matrices(self.dev_camera_matrix[j], self.dev_dist_coefs[j])
            # fx is zero only when reset
            calibrated = values["fx"] != 0
            for name, variables in shown.items():
                mean, sd = [v[j] for v in variables]
                decimals = PIXEL_DECIMALS if name in MATRIX else 5
                if calibrated and name in self.fixed_names[j]:
                    # zero is a valid value
                    set_number(mean, values[name], decimals, True)
                    sd.set(self._("fixed"))
                    fixed += [mean, sd]
                else:
                    set_number(mean, values[name], decimals)
                    set_number(sd, deviations[name], decimals)
            set_number(self.rms_text[j], self.rms[j])
        self.frm_intrinsics.set_fixed(fixed)
        # zeros are valid, e.g. for parallel cameras
        available = bool(np.any(self.R_stereo))
        angles = rotation_to_euler(self.R_stereo)
        if r_cameras2:
            distance = np.linalg.norm(self.T_stereo)
            set_number(self.distance_text, distance, LENGTH_DECIMALS, available)
        for j in range(r_cameras2):
            if j == 2:
                set_number(self.rms_text[j], self.rms[j])
            set_number(self.T_text[j], self.T_stereo[j][0], LENGTH_DECIMALS, available)
            set_number(self.euler_text[j], angles[j], ANGLE_DECIMALS, available)
            for i in range(3):
                set_number(self.R_text[i][j], self.R_stereo[i][j], available=available)
        extrinsics = [self.distance_text, *self.T_text, *self.euler_text, *sum(self.R_text, [])]
        self.frm_extrinsics.set_fixed(extrinsics if available and self.fixed_extrinsics else [])
        self.update_status()
        self.update_scene()
