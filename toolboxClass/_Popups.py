import logging
import platform

import cv2
import matplotlib
import numpy as np
import PIL
import PySide6
from PySide6.QtCore import QEventLoop, Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPlainTextEdit,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from toolboxClass.fixed_functions import PARAMETERS
from toolboxClass.miscTools.plot_patterns import (
    find_square,
    plot_chessboard,
    plot_circle_grid,
    plot_points,
)
from toolboxClass.miscTools.settings import LANGUAGES, load_settings, save_settings
from toolboxClass.miscTools.variables import Variable
from toolboxClass.miscTools.widgets import (
    FLOAT,
    INTEGER,
    SIGNED_FLOAT,
    IconLabel,
    PatternCanvas,
    VariableCheckBox,
    VariableComboBox,
    VariableEntry,
    VariableRadioButton,
    push_button,
    set_text,
    small_label,
)
from toolboxClass.partial_functions import N_DOTS, are_valid_dots
from toolboxClass.version import __version__

logging.basicConfig(level=logging.ERROR)

# largest side of the drawing of the configured target in pixels
TARGET_SIZE = 300
# size of the preview of the pattern in pixels
PREVIEW_SIZE = 230
# size of the details about the imported images in pixels
DETAILS_SIZE = (500, 250)
# font size of messages compared to other texts
MESSAGE_FONT = 0.8
# sizes of the GUI in the settings, besides the automatic one
SCALINGS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
WEBSITE = "https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox"


class Mixin:
    def create_popup(self, title):
        """Function to create an empty popup, show_popup() makes it visible.

        Returns:
            QVBoxLayout: Layout of the popup, its size is adapted to the content.
        """
        # the widgets of a closed popup exist until the next one is created
        if self.popup is not None:
            self.popup.close()
            self.popup.deleteLater()
        self.popup = QDialog(self.master)
        self.popup.setWindowTitle(title)
        # interact only with popup
        self.popup.setWindowModality(Qt.WindowModality.ApplicationModal)
        layout = QVBoxLayout(self.popup)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        return layout

    def show_popup(self):
        """Function to show the popup in the center of the main window."""
        self.popup.show()

    def update_popup(self, user_input=True):
        """Function to update the GUI during long operations.

        Args:
            user_input: False to ignore clicks and keys until the operation is finished.

        Returns:
            bool: False when the popup was closed.
        """
        popup = self.popup
        flags = QEventLoop.ProcessEventsFlag.AllEvents
        if not user_input:
            flags = QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
        QApplication.processEvents(flags)
        return self.popup is popup and popup.isVisible()

    def add_frame(self, layout):
        """Function to add a frame with a vertical layout, returns both."""
        frame = QWidget()
        layout.addWidget(frame)
        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(0, 0, 0, 0)
        return frame, frame_layout

    def add_message(self, layout, color=None):
        """Function to add an empty label with a small font for messages."""
        label = small_label(MESSAGE_FONT, color)
        layout.addWidget(label)
        return label

    def add_entry(self, layout, text, variable, pattern=INTEGER):
        """Function to add an entry with its name and a label for errors, returns the label."""
        layout.addWidget(QLabel(text))
        layout.addWidget(VariableEntry(variable, pattern))
        return self.add_message(layout, "red")

    def add_progress_bar(self, layout):
        """Function to add a progress bar, see set_progress()."""
        self.progbar = QProgressBar()
        self.progbar.setRange(0, 100)
        self.progbar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progbar.setFormat("%p %")
        self.progbar.setValue(0)
        layout.addWidget(self.progbar)

    def set_progress(self, c_percent):
        """Function to show the progress, c_percent is between 0 and 1."""
        self.progbar.setValue(int(c_percent * 100))

    def add_status_table(self, layout, rows, n_columns):
        """Function to add a table with the steps in its first column, returns its labels."""
        grid = QGridLayout()
        layout.addLayout(grid)
        labels = []
        for j, texts in enumerate(rows):
            labels.append([QLabel() for _ in range(n_columns)])
            for i, label in enumerate(labels[j]):
                grid.addWidget(label, j, i)
            for label, text in zip(labels[j], texts):
                label.setText(text)
        return labels

    def add_group(self, layout, title):
        """Function to add a frame with a title, returns its vertical layout."""
        group = QGroupBox(title)
        layout.addWidget(group)
        return QVBoxLayout(group)

    def add_radio_group(self, layout, title, variable, choices, command=None):
        """Function to add a selection with all choices visible.

        Args:
            layout: Layout of the popup.
            title: Title of the frame.
            variable: Variable to change.
            choices: Text and value of each choice.
            command: Function called after the user selected another value.

        Returns:
            QGroupBox: Frame with the choices.
        """
        group = QGroupBox(title)
        layout.addWidget(group)
        row = QHBoxLayout(group)
        for text, value in choices:
            button = VariableRadioButton(text, variable, value)
            if command is not None:
                button.clicked.connect(command)
            row.addWidget(button)
        row.addStretch(1)
        return group

    def add_options(self, layout):
        """Function to add the options of the calibration, both dialogs change the same ones."""
        grid = QGridLayout()
        layout.addLayout(grid)
        rows = [
            (self._("Use intrinsics guess"), self.p_intrinsics_guess),
            (self._("Fix principal point"), self.p_fix_point),
            (self._("Fix aspect ratio"), self.p_fix_ratio),
            (self._("Set zero tangent distance (p1 = p2 = 0)"), self.p_zero_tangent_distance),
            (self._("Fix distortion coefficients"), None),
            ("  k1:", self.p_fix_k1),
            ("  k2:", self.p_fix_k2),
            ("  k3:", self.p_fix_k3),
        ]
        for i, (text, variable) in enumerate(rows):
            grid.addWidget(QLabel(text), i, 0)
            if variable is not None:
                grid.addWidget(VariableCheckBox(variable), i, 1)

    def add_fixed_values(self, layout):
        """Function to add the fixed intrinsic parameters of each camera."""
        grid = QGridLayout()
        layout.addLayout(grid)
        n_cameras = self.n_cameras or 2
        names = {"p1": "k3 (p1)", "p2": "k4 (p2)", "k3": "k5 (k3)"}
        for row, name in enumerate(PARAMETERS):
            grid.addWidget(QLabel(names.get(name, name)), row + 1, 0)
        for j in range(n_cameras):
            grid.addWidget(QLabel(self._("Camera %d") % (j + 1)), 0, 2 * j + 1, 1, 2)
            row = 1
            for group, fix in self.fix_group[j].items():
                check = VariableCheckBox(fix)
                # one checkbox for all parameters of the group
                grid.addWidget(check, row, 2 * j + 1, len(group), 1)
                for name in group:
                    entry = VariableEntry(self.fixed_values[j][name], SIGNED_FLOAT)
                    entry.setEnabled(fix.get())
                    check.toggled.connect(entry.setEnabled)
                    grid.addWidget(entry, row, 2 * j + 2)
                    row += 1
            button = push_button(self._("Load file"), lambda j=j: self.load_fixed_values(j))
            grid.addWidget(button, row, 2 * j + 1, 1, 2)
        self.label_fixed = self.add_message(layout, "red")

    def add_fixed_group(self, layout):
        """Function to add the group with the fixed intrinsic parameters."""
        self.frm_fixed, frm_layout = self.add_frame(layout)
        self.add_fixed_values(self.add_group(frm_layout, self._("Fixed intrinsics")))
        self.add_hint(
            self.frm_fixed,
            self._(
                "The selected parameters keep the entered value. When all parameters are fixed, "
                "only the position\nof the cameras is calculated. A file with exported "
                "intrinsics selects and fills all parameters."
            ),
        )

    def popup_configuration(self):
        """Function to create popup for the options of the calibration."""
        layout = self.create_popup(self._("Settings calibration"))
        self.add_options(self.add_group(layout, self._("Options")))
        self.add_fixed_group(layout)
        layout.addWidget(push_button(self._("Exit"), self.popup.close))
        self.show_popup()

    def pattern_default(self, *args):
        """Function to set default pattern parameters when the pattern type is changed."""
        if (
            self._("Chessboard") in self.pattern_type.get()
            or self._("Radon Chessboard") in self.pattern_type.get()
        ):
            self.feature_distance.set(50)
            self.pattern_width.set(9)
            self.pattern_height.set(6)
        elif self._("Asymmetric Grid") in self.pattern_type.get():
            self.feature_distance.set(100)
            self.pattern_width.set(9)
            self.pattern_height.set(4)
        elif self._("Symmetric Grid") in self.pattern_type.get():
            self.feature_distance.set(50)
            self.pattern_width.set(7)
            self.pattern_height.set(6)

    def is_partial_selected(self):
        """Function returning whether only a part of the target has to be visible."""
        return (
            self.partial_target.get()
            and self._("Images") in self.pattern_load.get()
            and self._("Radon Chessboard") in self.pattern_type.get()
        )

    def clear_dots(self, *args):
        """Function called when another target is selected."""
        self.target_dots = set()
        self.update_dots()

    def toggle_dot(self, x, y):
        """Function to add or remove a dot after a click on the drawing of the target."""
        if not self.is_partial_selected() or not self.p_width or not self.p_height:
            return
        width, height = self.c_pattern.width(), self.c_pattern.height()
        square = find_square(self.p_width, self.p_height, width, height, x, y)
        if square in self.target_dots:
            self.target_dots.remove(square)
        elif square is not None and len(self.target_dots) < N_DOTS:
            self.target_dots.add(square)
        self.check_errors_and_plot()

    def update_dots(self):
        """Function to show how the position of the dots is defined."""
        if self.c_pattern is None:
            return
        self.frm_partial.setVisible(self._("Radon Chessboard") in self.pattern_type.get())
        for widget in (self.btn_dots, self.label_dots):
            widget.setVisible(self.is_partial_selected())
        n = len(self.target_dots)
        if n == 0:
            text = self._(
                "Click on the three squares with a dot in the\ndrawing, or detect them from an "
                "image showing\nthe complete target."
            )
        elif n < N_DOTS:
            text = self._("%d of 3 dots selected") % n
        elif are_valid_dots(self.target_dots):
            text = self._("The position of the three dots is known")
        else:
            text = self._("The dots must not be in one line")
        set_text(
            self.label_dots, text, None if are_valid_dots(self.target_dots) or n == 0 else "red"
        )
        self.update_session_buttons()

    def plot_pattern(self, canvas, width, height):
        """Function to draw the selected pattern type on a canvas of the given size."""
        if self._("Chessboard") in self.pattern_type.get():
            radon = self._("Radon Chessboard") in self.pattern_type.get()
            # while they are entered or when they are known
            known = self.is_partial_selected() or are_valid_dots(self.target_dots)
            dots = self.target_dots if radon and known else ()
            plot_chessboard(canvas, self.p_width, self.p_height, width, height, dots, radon)
        else:
            plot_circle_grid(
                canvas,
                self.p_width,
                self.p_height,
                width,
                height,
                symmetric=self._("Symmetric Grid") in self.pattern_type.get(),
            )

    def target_popup(self):
        """Function to create popup showing the target of the active session."""
        layout = self.create_popup(self._("Configured target"))

        size = round(TARGET_SIZE * self.scaling)
        if self._("Images") in self.pattern_load.get():
            rows = [
                (self._("Pattern type "), self.pattern_type.get()),
                (self._("Pattern width "), self.p_width),
                (self._("Pattern height "), self.p_height),
                (self._("Feature distance (mm) "), "{:g}".format(self.f_distance)),
            ]
            if self.m_partial:
                rows.append((self._("Partially visible target?"), self._("Yes")))
            # number of drawn cells, to keep the proportions of the target
            if self._("Chessboard") in self.pattern_type.get():
                cells = self.p_width + 1, self.p_height + 1
            elif self._("Asymmetric Grid") in self.pattern_type.get():
                cells = self.p_width, 2 * self.p_height
            else:
                cells = self.p_width, self.p_height
            step = max(size // max(cells), 1)
            # the plot functions leave a border of two pixels
            width, height = [min(step * c, size) + 2 for c in cells]
            canvas = PatternCanvas(width, height)
            self.plot_pattern(canvas, width, height)
        else:
            points = np.reshape(self.object_pattern, (-1, 3))
            rows = [
                (self._("Number of 3D points "), len(points)),
                (self._("Image width "), self.image_width.get()),
                (self._("Image height "), self.image_height.get()),
            ]
            canvas = PatternCanvas(size, size)
            plot_points(canvas, points[:, :2], size, size)
        rows.append((self._("Stereo mode?"), self._("Yes") if self.m_stereo else self._("No")))

        grid = QGridLayout()
        layout.addLayout(grid)
        for i, (name, value) in enumerate(rows):
            grid.addWidget(QLabel(name), i, 0)
            grid.addWidget(QLabel(str(value)), i, 1)
        layout.addWidget(canvas, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(push_button(self._("Exit"), self.popup.close))
        self.show_popup()

    def check_errors_and_plot(self, *args):
        """Function for updating the drawing of the pattern when adding a new session.

        Also shows errors and warnings depending on the range of the parameters.
        """
        if self.c_pattern is None or self.l_error is None:
            logging.error(self._("c_pattern does not exist"))
            return
        self.c_pattern.clear()
        self.update_dots()

        # Clear warnings
        self.l_error.clear()
        if self._("Images") in self.pattern_load.get():
            # set continue flag in true
            b_continue = True
            # check range of pattern width, update the continue flag and
            # show error if applies
            try:
                self.p_width = self.pattern_width.get()
                if self.p_width < 2:
                    self.label_msg[0].setText(self._("width parameter must be greater than one"))
                    b_continue = False
                else:
                    self.label_msg[0].setText("")
            except ValueError:
                self.label_msg[0].setText(self._("width parameter can not be empty"))
                b_continue = False
            # check range of pattern height, update the continue flag and show
            # error if applies
            try:
                self.p_height = self.pattern_height.get()
                if self.p_height < 2:
                    self.label_msg[1].setText(self._("height parameter must be greater than one"))
                    b_continue = False
                else:
                    self.label_msg[1].setText("")
            except ValueError:
                self.label_msg[1].setText(self._("height parameter can not be empty"))
                b_continue = False
            # check range of pattern length and show error if applies
            try:
                self.f_distance = self.feature_distance.get()
                if self.f_distance == 0:
                    self.label_msg[2].setText(self._("length parameter must be greater than zero"))
                else:
                    self.label_msg[2].setText("")
            except ValueError:
                self.label_msg[2].setText(self._("length parameter can not be empty"))

            if b_continue:
                self.plot_pattern(self.c_pattern, self.c_pattern.width(), self.c_pattern.height())

                # check if width and height parameters are an odd-even pair
                # and show warnings if applies
                if (self.p_width + self.p_height) % 2 == 0:
                    self.l_error.show_warning(
                        self._("width and height parameters\n")
                        + self._("should be an odd-even pair"),
                        "background: #fff0b3; color: black;",
                    )

        else:
            # check the image size and show error if applies
            try:
                if self.image_width.get() == 0:
                    self.label_msg[3].setText(self._("width parameter must be greater than zero"))
                else:
                    self.label_msg[3].setText("")
            except ValueError:
                self.label_msg[3].setText(self._("width parameter can not be empty"))
            # check range of pattern height, update the continue flag and show
            # error if applies
            try:
                if self.image_height.get() == 0:
                    self.label_msg[4].setText(self._("height parameter must be greater than zero"))
                else:
                    self.label_msg[4].setText("")
            except ValueError:
                self.label_msg[4].setText(self._("height parameter can not be empty"))

            # load 3D points to object_pattern
            if self.load_files[0]:
                set_3D_points = np.fromfile(self.load_files[0][0], dtype=np.float32, sep=",")
                n_points = int(len(set_3D_points) / 3)
                self.object_pattern = set_3D_points.reshape((n_points, 1, 3))
        self.update_session_buttons()

    def add_session_popup(self):
        """Function to create popup for add session button."""
        layout = self.create_popup(self._("Add Session"))
        self.pattern_load.set(self._("Images"))

        frm_type = self.add_radio_group(
            layout,
            self._("1. File type"),
            self.pattern_load,
            [(self._("Images"), self._("Images")), (self._("Text"), self._("Text"))],
            self.modify_add_session_popup,
        )
        frm_cameras = self.add_radio_group(
            layout,
            self._("2. Cameras"),
            self.mode_stereo,
            [(self._("One camera"), False), (self._("Stereo"), True)],
        )
        folders = self.add_group(layout, self._("3. Folders"))
        self.add_folder_rows(folders)
        target = self.add_group(layout, self._("4. Target"))
        # parameters on the left and preview of the pattern on the right, only for images
        self.frm_images = QWidget()
        target.addWidget(self.frm_images)
        columns = QHBoxLayout(self.frm_images)
        columns.setContentsMargins(0, 0, 0, 0)
        parameters = QVBoxLayout()
        columns.addLayout(parameters)
        parameters.addWidget(QLabel(self._("Pattern type ")))
        pattern_types = VariableComboBox(
            self.pattern_type,
            [
                self._("Chessboard"),
                self._("Radon Chessboard"),
                self._("Asymmetric Grid"),
                self._("Symmetric Grid"),
            ],
        )
        parameters.addWidget(pattern_types)
        self.add_hint(
            pattern_types,
            self._(
                "Radon Chessboard: target with a round border and three dots. Its detection is\n"
                "more robust against noise and can also be used for normal chessboards."
            ),
        )
        self.btn_detect = push_button(self._("Detect from images"), self.detect_pattern)
        parameters.addWidget(self.btn_detect)
        self.label_detect = self.add_message(parameters)
        self.label_msg[0] = self.add_entry(parameters, self._("Pattern width "), self.pattern_width)
        self.label_msg[1] = self.add_entry(
            parameters, self._("Pattern height "), self.pattern_height
        )
        self.label_msg[2] = self.add_entry(
            parameters, self._("Feature distance (mm) "), self.feature_distance, FLOAT
        )
        self.frm_partial, frm_layout = self.add_frame(parameters)
        row = QHBoxLayout()
        frm_layout.addLayout(row)
        row.addWidget(QLabel(self._("Partially visible target?")))
        row.addWidget(VariableCheckBox(self.partial_target))
        row.addStretch(1)
        self.btn_dots = push_button(self._("Detect dots"), self.detect_dots)
        frm_layout.addWidget(self.btn_dots)
        self.label_dots = self.add_message(frm_layout)
        self.add_hint(
            self.frm_partial,
            self._(
                "For radon targets with three dots. The images can show only a part of the "
                "target,\nbut the dots have to be visible."
            ),
        )
        size = round(PREVIEW_SIZE * self.scaling)
        self.c_pattern = PatternCanvas(size, size)
        self.c_pattern.clicked.connect(self.toggle_dot)
        columns.addWidget(self.c_pattern)

        # only for text files
        self.frm_text, frm_layout = self.add_frame(target)
        frm_layout.addWidget(push_button(self._("3D points of pattern (mm)"), self.load_3D_points))
        self.l_load_files[0] = self.add_message(frm_layout)
        self.frm_text.hide()

        # images have a known size, text files do not
        self.frm_image_size, frm_layout = self.add_frame(target)
        self.label_msg[3] = self.add_entry(frm_layout, self._("Image width "), self.image_width)
        self.label_msg[4] = self.add_entry(frm_layout, self._("Image height "), self.image_height)
        self.frm_image_size.hide()

        # always visible
        frm_start, frm_layout = self.add_frame(layout)
        self.l_error = IconLabel()
        frm_layout.addWidget(self.l_error)
        row = QHBoxLayout()
        frm_layout.addLayout(row)
        self.btn_start = push_button(self._("Start"), self.add_session)
        row.addWidget(self.btn_start)
        row.addWidget(push_button(self._("Cancel"), self.popup.close))

        self.add_hint(
            frm_type,
            self._(
                "The toolbox is capable of chessboard, asymetric and symmetric circle "
                "targets (choose images). If the \nused target is none of them, please "
                "input txt-files with the given features (see documentation)."
            ),
        )
        self.add_hint(
            self.frm_images,
            self._(
                "The parameters of the target must be entered: The number of features "
                "in the width and height, as well \nas their real world distance. "
                "Examples for the parameterization are given in the documentation."
            ),
        )
        self.add_hint(
            self.frm_image_size, self._("The width and height of the images must be entered.")
        )
        self.add_hint(frm_cameras, self._("Setting whether stereo mode should be used."))
        self.add_hint(
            frm_start, self._("Starts the session and imports all files of the selected folders.")
        )

        # Setting pattern feature variables
        self.mode_stereo.set(False)
        self.partial_target.set(False)
        self.pattern_type.set(self._("Chessboard"))
        self.clear_dots()

        self.show_popup()

    def modify_add_session_popup(self, *args):
        """Function to modify add_session popup by changing pattern load selection box."""
        text = self._("Text") in self.pattern_load.get()
        if text:
            self.image_width.set(240)
            self.image_height.set(320)
        self.frm_images.setVisible(not text)
        self.frm_text.setVisible(text)
        self.frm_image_size.setVisible(text)
        set_text(self.l_load_files[0], self._("Select the file with the 3D points"))
        self.load_files[0] = None
        self.object_pattern = None
        self.check_errors_and_plot()
        # other files are used
        self.update_session_folders()

    def modify_play_popup(self, *args):
        """Function to delete the results when another calibration method is selected."""
        self.enable_export(False, False)
        # reset all values
        self.reset_camera_parameters()
        self.reset_error()
        self.updateCameraParametersGUI()
        self.loadBarError([0, 1])
        self.reset_play_popup()

    def reset_status(self):
        """Function to reset the state and time of all steps for clustering."""
        for labels in self.label_status[1:]:
            for label in labels[1:]:
                label.setText("")

    def reset_play_popup(self):
        """Function to adjust the popup according to the selected calibration method."""
        self.load_files = [None, None, None]
        for label in self.l_load_files:
            set_text(label, "")

        self.reset_status()
        # reset values status for loading
        for labels in self.label_status_l[1:]:
            labels[1].setText("")
        self.label_status_l[3][0].setText(self._("3. Loading Extrinsics"))

        clustering = self._("Clustering") in self.how_to_calibrate.get()
        if clustering:
            self.set_progress(0)
            self.lb_time.setText("")
        self.frm_clustering.setVisible(clustering)
        self.frm_load.setVisible(not clustering)
        # all loaded parameters are fixed
        self.frm_fixed.setVisible(clustering)

    def popupmsg(self):
        """Function to show popup with information about the importing images process."""
        layout = self.create_popup(self._("Information imported images"))
        l_msg = QLabel()
        l_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(l_msg)
        self.add_progress_bar(layout)

        # text for additional details
        text_detail = QPlainTextEdit()
        text_detail.setReadOnly(True)
        text_detail.setFixedSize(*[round(s * self.scaling) for s in DETAILS_SIZE])
        text_detail.hide()
        layout.addWidget(text_detail)

        # button for getting more or less details
        b_details = push_button(
            self._("\u2b07 more details"), lambda: self.show_details(b_details, text_detail)
        )
        b_cancel = push_button(self._("Cancel"), lambda: self.cancel_importing(b_cancel))
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(b_details)
        row.addWidget(b_cancel)
        self.show_popup()
        return l_msg, text_detail, b_cancel

    def cancel_importing(self, button):
        """Function to cancel the importing images process and when finished, close the popup."""
        if button.text() == self._("Cancel"):
            self.continue_importing = False
            button.setText(self._("Exit"))
        else:
            self.popup.close()

    def show_details(self, button, text_detail):
        """Function to show more or less details about the images not imported."""
        if "\u2b07" in button.text():
            text_detail.show()
            button.setText(self._("\u2b06 less details"))
        else:
            text_detail.hide()
            button.setText(self._("\u2b07 more details"))

    def play_popup(self):
        """Function to create popup for the calibration."""
        columns = QHBoxLayout()
        self.create_popup(self._("Camera Calibration")).addLayout(columns)
        layout = QVBoxLayout()
        columns.addLayout(layout)
        options = QVBoxLayout()
        columns.addLayout(options)
        self.add_options(self.add_group(options, self._("Options")))
        self.add_fixed_group(options)
        options.addStretch(1)

        frm_method, frm_layout = self.add_frame(layout)
        frm_layout.addWidget(QLabel(self._("How to get camera parameters?")))
        method = VariableComboBox(
            self.how_to_calibrate, [self._("Clustering calculation"), self._("Load from file")]
        )
        method.textActivated.connect(self.modify_play_popup)
        frm_layout.addWidget(method)

        # load the parameters from files
        self.frm_load, frm_layout = self.add_frame(layout)
        texts = [self._("Intrinsics 1 camera")]
        if self.m_stereo:
            texts += [self._("Intrinsics 2 camera"), self._("Extrinsics")]
        for j in range(3):
            if j < len(texts):
                button = push_button(texts[j], lambda j=j: self.assign_filename(j))
                frm_layout.addWidget(button)
            self.l_load_files[j] = self.add_message(frm_layout)
            self.l_load_files[j].setVisible(j < len(texts))
        stereo = self.n_cameras == 2
        self.label_status_l = self.add_status_table(
            frm_layout,
            [
                (self._("Steps"), self._("State")),
                (self._("1. Loading Intrinsics 1"),),
                (self._("2. Loading Intrinsics 2"),),
                (self._("3. Loading Extrinsics"),),
                (self._("4. Calculating Error") if stereo else self._("2. Calculating Error"),),
            ],
            2,
        )
        if not stereo:
            for label in self.label_status_l[2] + self.label_status_l[3]:
                label.hide()

        # calibrate with groups of images
        self.frm_clustering, frm_layout = self.add_frame(layout)
        frm_layout.addWidget(QLabel(self._("Number of images (n) ")))
        frm_layout.addWidget(QLabel(str(self.n_total.get())), 0, Qt.AlignmentFlag.AlignHCenter)
        self.c_r.set(self.n_total.get())
        self.c_k.set(1)
        self.label_msg[0] = self.add_entry(frm_layout, self._("Number of groups (k) "), self.c_k)
        self.label_msg[1] = self.add_entry(
            frm_layout, self._("Number of elements per group (r) "), self.c_r
        )
        self.add_progress_bar(frm_layout)
        self.lb_time = self.add_message(frm_layout)
        self.label_status = self.add_status_table(
            frm_layout,
            [
                (self._("Steps"), self._("State"), self._("Time (s)")),
                (self._("1. Clustering"),),
                (self._("2. Averaging"),),
                (self._("3. Calculating Projections"),),
                (self._("4. Calculating Error"),),
                (self._("TOTAL"),),
            ],
            3,
        )

        frm_buttons = QWidget()
        layout.addWidget(frm_buttons)
        row = QHBoxLayout(frm_buttons)
        row.setContentsMargins(0, 0, 0, 0)
        # disabled during the calibration
        self.btn_calibrate = push_button(self._("Calibrate"), self.play)
        row.addWidget(self.btn_calibrate)
        row.addWidget(push_button(self._("Exit"), self.popup.close))

        self.add_hint(frm_method, self._("Choose between ."))
        self.add_hint(
            self.frm_load,
            self._("The textfiles with the saved intrinsic parameters are to be loaded."),
        )
        self.add_hint(
            self.frm_clustering,
            self._(
                "The parameters for the number of calibrations and the number of "
                "images per calibration must be set here. For \na simple calibration, "
                "enter k=1 and the maximum number of images (presettings). For a good "
                "calibration, at \nleast r = 10 images should be selected usually."
            ),
        )
        self.add_hint(frm_buttons, self._("Start of the calibration."))

        # keep the results, the popup can be closed without a calibration
        self.reset_play_popup()
        self.show_popup()

    def popup_error(self, title, message):
        """Function to create popup with an error."""
        layout = self.create_popup(title)
        label = IconLabel()
        label.show_error(message)
        layout.addWidget(label)
        layout.addWidget(push_button(self._("Okay"), self.popup.close))
        self.show_popup()

    def popup_importing_fails(self, message):
        """Function to create error popup when selecting invalid images folders."""
        self.popup_error(self._("Importing error"), message)

    def popupmsg_closing(self, command):
        """Function to create popup for confirming to close the session.

        Args:
            command: Function called when it is confirmed.
        """
        layout = self.create_popup(self._("Close session"))
        layout.addWidget(
            QLabel(
                self._(
                    "\nDo you want to close the session? Results which were not exported "
                    "are lost.\nThe image files are not changed.\n"
                )
            )
        )
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(push_button(self._("Yes"), command))
        row.addWidget(push_button(self._("Cancel"), self.popup.close))
        self.show_popup()

    def settings_popup(self):
        """Function to create popup for the settings of the program."""
        layout = self.create_popup(self._("Settings"))
        language, scaling = load_settings()
        languages = {name: key for key, name in LANGUAGES.items()}
        factors = {"%g %%" % (100 * f): f for f in sorted({*SCALINGS, scaling or 1.0})}
        factors = {self._("Automatic"): None, **factors}
        self.setting_language = Variable(LANGUAGES[language or self.language])
        self.setting_scaling = Variable(next(t for t, f in factors.items() if f == scaling))

        grid = QGridLayout()
        layout.addLayout(grid)
        grid.addWidget(QLabel(self._("Language")), 0, 0)
        grid.addWidget(VariableComboBox(self.setting_language, languages), 0, 1)
        grid.addWidget(QLabel(self._("Size of the program")), 1, 0)
        grid.addWidget(VariableComboBox(self.setting_scaling, factors), 1, 1)
        self.add_message(layout).setText(self._("Changes are used after the next start."))

        def save():
            save_settings(
                languages[self.setting_language.get()], factors[self.setting_scaling.get()]
            )
            self.popup.close()

        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(push_button(self._("Save"), save))
        row.addWidget(push_button(self._("Cancel"), self.popup.close))
        self.show_popup()

    def about_popup(self):
        """Function to create popup with information about the program."""
        layout = self.create_popup(self._("About"))
        name = small_label(1.2)
        name.setText("<b>%s %s</b>" % (self._("MRT Camera Calibration Toolbox"), __version__))
        layout.addWidget(name)
        link = QLabel('<a href="{0}">{0}</a>'.format(WEBSITE))
        link.setOpenExternalLinks(True)
        layout.addWidget(link)
        layout.addWidget(QLabel(self._("License: GNU General Public License, version 3")))
        versions = [
            ("Python", platform.python_version()),
            ("OpenCV", cv2.__version__),
            ("NumPy", np.__version__),
            ("Matplotlib", matplotlib.__version__),
            ("Pillow", PIL.__version__),
            ("PySide6", PySide6.__version__),
        ]
        label = QLabel("\n".join("%s %s" % v for v in versions))
        # to copy them to a bug report
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(label)
        layout.addWidget(push_button(self._("Okay"), self.popup.close))
        self.show_popup()

    def popupmsg_changes(self):
        """Function to create popup for changes confirmation."""
        layout = self.create_popup(self._("Confirm changes"))
        label = IconLabel()
        label.show_warning(self._("Are you sure you want to change the feature position?"))
        layout.addWidget(label)
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(push_button(self._("Yes"), self.change_position_feature))
        row.addWidget(push_button(self._("No"), self.popup.close))
        self.show_popup()
