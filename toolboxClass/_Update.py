import logging

import numpy as np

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
        for j in range(r_cameras1):
            set_number(self.fx[j], self.camera_matrix[j][0][0], PIXEL_DECIMALS)
            set_number(self.fy[j], self.camera_matrix[j][1][1], PIXEL_DECIMALS)
            set_number(self.cx[j], self.camera_matrix[j][0][2], PIXEL_DECIMALS)
            set_number(self.cy[j], self.camera_matrix[j][1][2], PIXEL_DECIMALS)
            set_number(self.sd_fx[j], self.dev_camera_matrix[j][0][0], PIXEL_DECIMALS)
            set_number(self.sd_fy[j], self.dev_camera_matrix[j][1][1], PIXEL_DECIMALS)
            set_number(self.sd_cx[j], self.dev_camera_matrix[j][0][2], PIXEL_DECIMALS)
            set_number(self.sd_cy[j], self.dev_camera_matrix[j][1][2], PIXEL_DECIMALS)
            set_number(self.k1[j], self.dist_coefs[j][0][0])
            set_number(self.k2[j], self.dist_coefs[j][1][0])
            set_number(self.k3[j], self.dist_coefs[j][2][0])
            set_number(self.k4[j], self.dist_coefs[j][3][0])
            set_number(self.k5[j], self.dist_coefs[j][4][0])
            set_number(self.sd_k1[j], self.dev_dist_coefs[j][0][0])
            set_number(self.sd_k2[j], self.dev_dist_coefs[j][1][0])
            set_number(self.sd_k3[j], self.dev_dist_coefs[j][2][0])
            set_number(self.sd_k4[j], self.dev_dist_coefs[j][3][0])
            set_number(self.sd_k5[j], self.dev_dist_coefs[j][4][0])
            set_number(self.rms_text[j], self.rms[j])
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
        self.update_status()
        self.update_scene()
