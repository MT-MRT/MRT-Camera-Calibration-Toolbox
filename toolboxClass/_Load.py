import logging

import cv2
import numpy as np
from PySide6.QtWidgets import QFileDialog

from toolboxClass.fixed_functions import PARAMETERS, parameters_from_matrices
from toolboxClass.load_functions import (
    detect_features,
    get_file_list,
    load_3d_points,
    parse_extrinsics,
    parse_intrinsics,
)
from toolboxClass.miscTools.widgets import set_text
from toolboxClass.partial_functions import (
    MIN_CORNERS,
    detect_partial_target,
    find_dots,
    visible_points,
)
from toolboxClass.target_functions import detect_target, most_common_target

logging.basicConfig(level=logging.ERROR)

# number of images used to detect the target, more only take longer
MAX_DETECTION_IMAGES = 20


class Mixin:
    def ask_text_file(self):
        """Function to select a text file, returns a list which is empty when cancelled."""
        file_names, _ = QFileDialog.getOpenFileNames(
            self.popup, "", "", self._("Text files") + " (*.txt)"
        )
        return file_names

    def load_3D_points(self):
        """Function to load 3D points from text."""
        self.load_files[0] = self.ask_text_file()
        if len(self.load_files[0]) == 0:
            self.object_pattern = None
            set_text(self.l_load_files[0], self._("File missing, please add"), "red")
        else:
            set_3D_points = load_3d_points(self.load_files[0][0])
            if set_3D_points is None:
                set_text(self.l_load_files[0], self._("No 3D points"), "red")
                self.object_pattern = None
            else:
                set_text(self.l_load_files[0], self.load_files[0][0].rsplit("/", 1)[1])
                self.check_errors_and_plot()

    def detect_pattern(self):
        """Function to set pattern type, width and height from some images."""
        file_names, _ = QFileDialog.getOpenFileNames(
            self.popup,
            self._("Please select some images of the target"),
            "",
            self._("All image files") + " (*.jpg *.png)",
        )
        if not file_names:
            return
        # use images from the whole selection
        n = min(len(file_names), MAX_DETECTION_IMAGES)
        file_names = [file_names[i * len(file_names) // n] for i in range(n)]

        # the popup can be closed or opened again during the detection
        button, label = self.btn_detect, self.label_detect
        button.setEnabled(False)
        targets = []
        for i, file_name in enumerate(file_names):
            set_text(label, self._("Processing {0} of {1} images\n").format(i + 1, n).strip())
            if not self.update_popup():
                return
            im = cv2.imread(file_name, 0)
            targets.append(None if im is None else detect_target(im))
        button.setEnabled(True)

        target, n_found = most_common_target(targets)
        if target is None:
            set_text(label, self._("No target detected"), "red")
            return
        pattern_type, width, height = target
        names = {
            "Chessboard": self._("Chessboard"),
            "Chessboard SB": self._("Chessboard SB"),
            "Asymmetric Grid": self._("Asymmetric Grid"),
            "Symmetric Grid": self._("Symmetric Grid"),
        }
        # The distance can not be detected. Keep the entered text, as changing
        # the pattern type sets a default value.
        distance = self.feature_distance.text()
        self.pattern_type.set(names[pattern_type])
        self.pattern_width.set(width)
        self.pattern_height.set(height)
        self.feature_distance.set(distance)
        if pattern_type == "Chessboard SB":
            self.learn_dots(file_names, width, height)
            self.check_errors_and_plot()
        set_text(label, self._("Detected in {0} of {1} images, please check").format(n_found, n))

    def learn_dots(self, file_names, width, height, update=None):
        """Function to get the position of the dots from an image with the complete target.

        Args:
            file_names: Images of the target.
            width, height: Size of the target.
            update: Function called before each image, stops when it returns False.
        """
        for file_name in file_names:
            if update is not None and not update():
                return
            im = cv2.imread(file_name, 0)
            dots = None if im is None else find_dots(im, width, height)
            if dots:
                self.target_dots = dots
                return

    def get_file_names(self, typeof, title_dialog):
        """Function for getting new files, returns a list for each camera."""
        filenames = [[] for _ in range(self.n_cameras)]
        # this is adding per file
        if typeof == "p":
            t_choose = self._("Please select a file for ") + title_dialog
            filenames[0], _ = QFileDialog.getOpenFileNames(self.master, t_choose, "", self.ftypes)
        # this is adding per folder
        else:
            list_path = []
            t_options = [self._(" (first camera)"), self._(" (second camera)")]
            while len(list_path) < self.n_cameras:
                # create dialog for adding folders
                t_choose = (
                    self._("Please select a folder for ") + title_dialog + t_options[len(list_path)]
                )
                path_folder = QFileDialog.getExistingDirectory(self.master, t_choose)
                # checks that the selected folder exists
                if path_folder:
                    list_path.append(path_folder)
                else:
                    break
            for j, p in enumerate(list_path):
                filenames[j] = get_file_list(p, self.valid_files)
        return filenames

    def assign_filename(self, j):
        """Function to load intrinsics (j = 0, 1) or extrinsics (j = 2)."""
        first_file = not any(self.load_files)
        self.load_files[j] = self.ask_text_file()
        if len(self.load_files[j]) == 0:
            set_text(self.l_load_files[j], "")
            # clear status check
            self.label_status_l[j + 1][1].setText("")
            return
        else:
            set_text(self.l_load_files[j], self.load_files[j][0].rsplit("/", 1)[1])
            # do not mix the loaded parameters with previous results
            if first_file:
                self.reset_camera_parameters()
            self.enable_export(False, False)
            f = open(self.load_files[j][0], "r")
            a = f.read()
            if j <= 1:
                self.camera_matrix[j], self.dist_coefs[j] = parse_intrinsics(a)
                self.fixed_names[j] = set(PARAMETERS)
            else:
                self.R_stereo, self.T_stereo = parse_extrinsics(a)
                self.fixed_extrinsics = True
            # update status check
            self.label_status_l[j + 1][1].setText("\u2714")
            if j == 2:
                self.label_status_l[3][0].setText(self._("3. Loading Extrinsics"))
            self.rms = [0, 0, 0]
            self.reset_error()
            self.updateCameraParametersGUI()
            self.loadBarError([0, 1])

    def load_fixed_values(self, j):
        """Function to fix all intrinsic parameters of a camera to the values of a file."""
        file_names = self.ask_text_file()
        if not file_names:
            return
        try:
            with open(file_names[0], encoding="utf-8") as f:
                values = parameters_from_matrices(*parse_intrinsics(f.read()))
        except (ValueError, IndexError, OSError) as e:
            logging.debug("%s: %s", file_names[0], e)
            self.label_fixed.setText(self._("The file contains no intrinsic parameters"))
            return
        self.label_fixed.setText("")
        for name, value in values.items():
            # without the rounding error of 32 bit
            self.fixed_values[j][name].set("%.8g" % value)
        for variable in self.fix_group[j].values():
            variable.set(True)

    def load_2D_points(self, file_name, j):
        """Function to load the 2D points of one file for camera j.

        Returns:
            tuple: (status, size, image, features) where status is 'ok',
                   'rejected' or 'invalid_size'.
        """
        # the first image defines the size
        size = self.size[j] if self.paths[j] else None

        if ".txt" in self.valid_files:
            if size is None:
                size = (self.image_height.get(), self.image_width.get())
            a = np.fromfile(file_name, dtype=np.float32, sep=",")
            a = a.reshape((int(len(a) / 2), 1, 2))
            self.p_height = 1
            self.p_width = len(a)
            return "ok", size, np.zeros(size), a

        # read image file
        im = cv2.imread(file_name, 0)
        if im is None:
            return "rejected", size, None, None
        if size is None:
            size = (min(im.shape), max(im.shape))
        # rotate portrait images, but not square ones
        if im.shape != size and im.shape == (size[1], size[0]):
            im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if im.shape != size:
            return "invalid_size", size, None, None

        if self.m_partial:
            features = detect_partial_target(im, self.p_width, self.p_height, self.target_dots)
            return ("rejected" if features is None else "ok"), size, im, features

        is_chessboard = self._("Chessboard") in self.pattern_type.get()
        is_chessboard_sb = self._("Chessboard SB") in self.pattern_type.get()
        is_asymmetric = self._("Asymmetric Grid") in self.pattern_type.get()
        is_symmetric = self._("Symmetric Grid") in self.pattern_type.get()
        ret, features = detect_features(
            im,
            self.pattern_type.get(),
            self.p_height,
            self.p_width,
            is_chessboard=is_chessboard,
            is_chessboard_sb=is_chessboard_sb,
            is_asymmetric=is_asymmetric,
            is_symmetric=is_symmetric,
        )
        # checks if the detection of features succeed
        return ("ok" if ret else "rejected"), size, im, features

    def add_file(self, typeof):
        """Function to add files to the session."""
        # one list of files for each camera
        file_names_2D_points = self.get_file_names(typeof, self._("2D points"))
        n_files = [len(f) for f in file_names_2D_points]

        if min(n_files) == 0:
            if self.m_stereo:
                self.popup_importing_fails(self._("\nThe folder has no valid files to import.\n"))
            return
        # for stereo mode, checks if the folders have the same number of valid files
        elif len(set(n_files)) > 1:
            self.popup_importing_fails(
                self._("\nThe number of files per folder has to be the same for each camera.\n")
            )
            return

        l_msg, text_detail, b_cancel = self.popupmsg()

        n_imported = 0
        rejected_images = []
        repeated_images = []
        no_valid_sized_images = []

        def summary():
            text = self._("Imported: {0}\n").format(n_imported)
            text += self._("Rejected: {0}\n").format(len(rejected_images))
            text += self._("Repeated: {0}\n").format(len(repeated_images))
            text += self._("Invalid sized: {0}\n").format(len(no_valid_sized_images))
            return text

        self.continue_importing = True
        if self.m_partial and not self.target_dots:
            l_msg.setText(self._("Searching an image with the complete target"))
            names = [f for pose in zip(*file_names_2D_points) for f in pose]
            self.learn_dots(
                names,
                self.p_width,
                self.p_height,
                lambda: self.update_popup() and self.continue_importing,
            )
            if not self.target_dots:
                if self.continue_importing:
                    l_msg.setText(
                        self._(
                            "The position of the three dots on the target is unknown.\n"
                            "Add an image showing the complete target as well, or start a new\n"
                            "session and click on the squares with a dot in the drawing."
                        )
                    )
                    self.cancel_importing(b_cancel)
                return

        # a pose is one image or, for stereo mode, one image of each camera
        for i, pose in enumerate(zip(*file_names_2D_points)):
            if not self.continue_importing:
                message = self._("Processed {0} of {1} images\n").format(
                    i * self.n_cameras, sum(n_files)
                )
                l_msg.setText(message + summary())
                break

            message = self._("Processing {0} of {1} images\n").format(
                (i + 1) * self.n_cameras, sum(n_files)
            )
            l_msg.setText(message)
            loaded = []
            for j, file_name in enumerate(pose):
                # checks if images isn't repeated
                if file_name in self.paths[j]:
                    repeated_images.append(file_name)
                    continue
                status, size, im, features = self.load_2D_points(file_name, j)
                if status == "rejected":
                    rejected_images.append(file_name)
                elif status == "invalid_size":
                    no_valid_sized_images.append(file_name)
                else:
                    loaded.append((size, im, features))

            # enough corners have to be seen by all cameras
            if len(loaded) == self.n_cameras:
                features = [f for _, _, f in loaded]
                hidden = not all(np.isfinite(f).all() for f in features)
                if hidden and len(visible_points(features[0], *features)[0]) < MIN_CORNERS:
                    rejected_images.extend(pose)
                    loaded = []

            # only add complete poses, so the images of both cameras always
            # correspond to each other
            if len(loaded) == self.n_cameras:
                for j, (size, im, features) in enumerate(loaded):
                    self.size[j] = size
                    self.paths[j].append(pose[j])
                    self.img_original[j].append(im)
                    self.detected_features[j].append(features)
                n_imported += self.n_cameras

            # percentage of completion of process
            c_percent = (i + 1) / n_files[0]
            self.set_progress(c_percent)
            l_msg.setText(message + summary())
            # if one or more images failed the importing, add info
            message = ""
            if rejected_images:
                message += self._("Rejected: \n{0}\n").format("\n".join(rejected_images))
            if repeated_images:
                message += self._("Repeated: \n{0}\n").format("\n".join(repeated_images))
            if no_valid_sized_images:
                message += self._("Invalid sized images: \n{0}\n").format(
                    "\n".join(no_valid_sized_images)
                )
            text_detail.setPlainText(message)

            # closing the popup also cancels the import
            if not self.update_popup():
                self.continue_importing = False

        if self.continue_importing:
            self.cancel_importing(b_cancel)

        # the new images have no results until the next calibration
        if n_imported:
            self.update = False

        # update total of images
        self.n_total.set(len(self.paths[0]))

        # mark existing results as not updated
        if n_imported and self.r_error[0]:
            self.loadBarError([0, 1])
