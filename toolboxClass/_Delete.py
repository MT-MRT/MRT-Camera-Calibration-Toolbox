import logging

from toolboxClass.delete_functions import (
    create_empty_camera_parameters,
    create_empty_error,
    delete_single_image_data,
)

logging.basicConfig(level=logging.ERROR)


class Mixin:
    def reset_error(self):
        """Function to reset error related variables."""
        (self.r_error, self.r_error_p, self.projected, self.projected_stereo) = create_empty_error()

    def reset_camera_parameters(self):
        """Function to reset all intrinsics and extrinsics parameters."""
        (
            self.camera_matrix,
            self.dev_camera_matrix,
            self.dist_coefs,
            self.dev_dist_coefs,
            self.R_stereo,
            self.T_stereo,
            self.rms,
        ) = create_empty_camera_parameters()

    def find_max_error_image(self):
        """Find the image with the highest reprojection error.

        Returns:
            int: Index of the image with the highest error.
        """
        max_error = -1
        max_error_index = 0
        # check if error data exists
        if self.r_error[0]:
            for i in range(len(self.r_error[0])):
                # for mono calibration use camera 0 error
                # for stereo use combined error from both cameras
                if self.n_cameras == 1:
                    error = self.r_error[0][i]
                else:
                    # combine errors from both cameras
                    error = (self.r_error[0][i] + self.r_error[1][i]) / 2
                if error > max_error:
                    max_error = error
                    max_error_index = i
        return max_error_index

    def del_single(self):
        """Function to delete with Del key one image."""
        # get current indices
        indices = self.listbox.curselection()
        if indices:
            self.update = False
            # sort indices in descending order to avoid index shifting
            indices = sorted(indices, reverse=True)
            # delete for each selected image the path, original image,
            # features, projections, and erros from the corresponding list
            for idx in indices:
                delete_single_image_data(
                    self.paths,
                    self.img_original,
                    self.detected_features,
                    self.projected,
                    self.projected_stereo,
                    self.r_error,
                    self.r_error_p,
                    self.n_cameras,
                    idx,
                )
            # update number of total poses
            self.n_total.set(self.n_total.get() - len(indices))
            # refresh the listbox
            self.loadImagesBrowser()
            # check if there are still images
            if self.n_total.get():
                # find the image with the highest error
                max_error_index = self.find_max_error_image()
                self.index.set(max_error_index)
                self.listbox.select_set(max_error_index)
                self.listbox.yview(max_error_index)
            else:
                # disable zoom in button
                self.btn_zoom_more.config(state="disabled")
                self.btn_zoom_less.config(state="disabled")
                self.btn_move_feature.config(state="disabled")
                self.btn_locate.config(state="disabled")
                # disable run calibration button
                self.btn_play.config(state="disabled")
                self.index.set(-1)
            # uses self.index which is updated in updatepicture
            self.loadBarError([0, 1])

    def del_all(self):
        """Function to delete all the session."""
        # enable the add session button
        self.btn_start.config(state="active")
        # disable the other toolbar buttons
        self.btn_add_file.config(state="disabled")
        self.btn_add_folder.config(state="disabled")
        self.btn_zoom_more.config(state="disabled")
        self.btn_zoom_less.config(state="disabled")
        self.btn_move_feature.config(state="disabled")
        self.btn_locate.config(state="disabled")
        self.btn_play.config(state="disabled")
        self.btn_delete.config(state="disabled")
        self.btn_settings.config(state="disabled")
        self.btn_target.config(state="disabled")
        self.btn_export.config(state="disabled")
        self.btn_export2.config(state="disabled")
        self.popup.destroy()
        # reset variables
        self.reset_camera_parameters()
        self.updateCameraParametersGUI()
        self.reset_error()
        self.loadBarError([0, 1])
        self.initializeVariables()
        self.index.set(-1)
        # set GUI for one camera
        self.frm[4].grid_forget()
        self.frm[5].grid_forget()
        self.frm[6].grid_forget()
        self.frm[8].grid_forget()
        self.frm[10].grid_forget()
