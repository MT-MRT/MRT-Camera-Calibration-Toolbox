import os
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMainWindow

from toolboxClass import MRTCalibrationToolbox
from toolboxClass._Actions import ICONS, MANUAL

# 'en' or 'de', None to use the settings of the program
language = None
# size of the GUI, e.g. 1.5 or 2, None to use the settings of the program
scaling = None

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = QMainWindow()
    my_gui = MRTCalibrationToolbox(window, language, scaling=scaling)
    if "--check" in sys.argv:
        # only test the start and the included files, used for the executable
        complete = os.path.isfile(MANUAL) and bool(os.listdir(ICONS))
        QTimer.singleShot(2000, lambda: app.exit(0 if complete else 1))
    sys.exit(app.exec())
