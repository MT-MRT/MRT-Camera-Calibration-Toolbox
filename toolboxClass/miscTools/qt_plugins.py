"""Use OpenCV and Qt in the same program."""

import os

import cv2


def remove_opencv_qt_paths():
    """Remove the paths to the Qt files of OpenCV, has to be called before starting Qt.

    On Linux the packages of opencv-python contain an own, older Qt version. Importing
    cv2 sets these paths for the whole program, PySide6 can not use the plugins.
    """
    folder = os.path.dirname(os.path.abspath(cv2.__file__))
    for name in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if os.environ.get(name, "").startswith(folder):
            del os.environ[name]
