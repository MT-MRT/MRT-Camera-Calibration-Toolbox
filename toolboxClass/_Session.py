import logging
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QGridLayout, QLabel

from toolboxClass.load_functions import get_file_list, select_poses
from toolboxClass.miscTools.widgets import push_button, set_text
from toolboxClass.partial_functions import are_valid_dots

logging.basicConfig(level=logging.ERROR)

# number of images used to detect the target or its dots, more only take longer
MAX_DETECTION_IMAGES = 20
IMAGE_FILES = [".jpg", ".png"]
TEXT_FILES = [".txt"]
# width for the name of a folder in pixels
FOLDER_WIDTH = 190


class Mixin:
    """Folders and checks of the dialog for a new session, see add_session_popup()."""

    def add_folder_rows(self, layout):
        """Function to add the selection of the folder of each camera."""
        self.session_folders = ["", ""]
        self.session_files = [[], []]
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.folder_rows = []
        for j, text in enumerate((self._("Folder camera 1..."), self._("Folder camera 2..."))):
            button = push_button(text, lambda j=j: self.select_session_folder(j))
            name = QLabel()
            name.setFixedWidth(round(FOLDER_WIDTH * self.scaling))
            remove = push_button(self._("Remove"), lambda j=j: self.set_session_folder(j, ""))
            for column, widget in enumerate((button, name, remove)):
                grid.addWidget(widget, j, column)
            # the button is only visible for a selected folder, keep the width of the popup
            grid.setColumnMinimumWidth(2, remove.sizeHint().width())
            self.folder_rows.append((button, name, remove))
        self.label_folders = self.add_message(layout)

    def select_session_folder(self, j):
        """Function to ask for the folder of a camera, cancelling keeps the current one."""
        # the folders of both cameras are often next to each other
        start = self.session_folders[j] or os.path.dirname(self.session_folders[1 - j])
        title = self._("Please select the folder of camera %d") % (j + 1)
        folder = QFileDialog.getExistingDirectory(self.popup, title, start)
        if folder:
            self.set_session_folder(j, folder)

    def set_session_folder(self, j, folder):
        """Function to use another folder, an empty name removes it."""
        self.session_folders[j] = folder
        self.update_session_folders()

    def update_session_folders(self, *args):
        """Function to search the files again and show their number."""
        if self.c_pattern is None:
            return
        images = self._("Images") in self.pattern_load.get()
        for j, (button, name, remove) in enumerate(self.folder_rows):
            folder = self.session_folders[j]
            self.session_files[j] = []
            if folder:
                try:
                    self.session_files[j] = get_file_list(
                        folder, IMAGE_FILES if images else TEXT_FILES
                    )
                except OSError as e:
                    logging.error("%s", e)
            n = len(self.session_files[j])
            text = self._("not selected")
            if folder:
                folder_name = os.path.basename(folder.rstrip("/\\")) or folder
                text = self._("%s (%d files)") % (folder_name, n)
            name.setText(
                name.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, name.width())
            )
            name.setToolTip(folder)
            remove.setVisible(bool(folder))
            for widget in (button, name):
                widget.setVisible(j == 0 or self.mode_stereo.get())
        if not self.mode_stereo.get():
            self.folder_rows[1][2].hide()
        self.update_session_buttons()

    def selected_files(self):
        """Function to return the files of each used camera."""
        return self.session_files[: 2 if self.mode_stereo.get() else 1]

    def folder_error(self):
        """Function to describe why the selected folders can not be used, "" if they can."""
        folders = self.session_folders[: 2 if self.mode_stereo.get() else 1]
        numbers = [len(f) for f in self.selected_files()]
        if not any(folders):
            return ""
        for j, (folder, n) in enumerate(zip(folders, numbers)):
            if folder and n == 0:
                return self._("The folder of camera %d has no valid files") % (j + 1)
        if not all(folders):
            return self._("Select a folder for both cameras or for none")
        if len(folders) == 2:
            if os.path.realpath(folders[0]) == os.path.realpath(folders[1]):
                return self._("Both cameras need different folders")
            if numbers[0] != numbers[1]:
                return self._("Both folders need the same number of files")
        return ""

    def is_session_valid(self):
        """Function to check all settings of the dialog."""
        if self._("Images") in self.pattern_load.get():
            messages = range(3)
        else:
            messages = range(3, 5)
            if self.object_pattern is None or not self.object_pattern.any():
                return False
        if any(self.label_msg[i].text() for i in messages) or self.folder_error():
            return False
        return not self.is_partial_selected() or are_valid_dots(self.target_dots)

    def update_session_buttons(self):
        """Function to enable the buttons which are possible with the current settings."""
        error = self.folder_error()
        if error:
            set_text(self.label_folders, error, "red")
        elif not any(self.selected_files()):
            set_text(
                self.label_folders,
                self._("Optional, the files can also be added to the session later."),
            )
        else:
            set_text(self.label_folders, "")
        self.label_folders.setVisible(bool(self.label_folders.text()))
        images = not error and any(self.selected_files()) and not self.detecting
        self.btn_detect.setEnabled(images)
        self.btn_dots.setEnabled(images and not any(self.label_msg[i].text() for i in range(2)))
        self.btn_start.setEnabled(self.is_session_valid() and not self.detecting)

    def detection_images(self):
        """Function to select some images of the folders, the same poses of both cameras."""
        files = self.selected_files()
        poses = select_poses(files, MAX_DETECTION_IMAGES // len(files))
        return [name for pose in poses for name in pose]

    def set_detecting(self, detecting):
        """Function to disable the buttons while the images are searched for the target."""
        self.detecting = detecting
        self.update_session_buttons()

    def show_detection_progress(self, label, i, n):
        """Function to show the progress, returns False when the dialog was closed."""
        set_text(label, self._("Processing {0} of {1} images\n").format(i + 1, n).strip())
        return self.update_popup()

    def detect_dots(self):
        """Function to get the position of the dots from the images of the folders."""
        popup = self.popup
        file_names = self.detection_images()
        n = len(file_names)
        size = self.p_width, self.p_height
        self.set_detecting(True)
        try:
            dots = self.find_dots_in_files(
                file_names, *size, lambda i: self.show_detection_progress(self.label_dots, i, n)
            )
        finally:
            self.detecting = False
        if self.popup is not popup or not popup.isVisible():
            return
        # the user can change the target meanwhile
        if dots and size == (self.p_width, self.p_height):
            self.target_dots = dots
        self.check_errors_and_plot()
        if not dots:
            set_text(
                self.label_dots,
                self._(
                    "No image shows the complete target.\nClick on the three squares with a dot "
                    "in the drawing."
                ),
                "red",
            )
