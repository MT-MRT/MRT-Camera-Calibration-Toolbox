"""Use OpenCV and Qt in the same program and in the executable."""

import os
import sys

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


def restore_library_path():
    """Do not use the libraries of the executable in other programs, e.g. to open a PDF.

    On Linux the executable sets LD_LIBRARY_PATH to its own libraries and saves the
    original value. It is only read at the start, this program still uses its libraries.
    """
    if not getattr(sys, "frozen", False) or not sys.platform.startswith("linux"):
        return
    original = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
    if original is None:
        os.environ.pop("LD_LIBRARY_PATH", None)
    else:
        os.environ["LD_LIBRARY_PATH"] = original
