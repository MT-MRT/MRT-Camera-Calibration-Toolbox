import sys

from PySide6.QtWidgets import QApplication, QMainWindow

from toolboxClass import MRTCalibrationToolbox

# 'en' or 'de', None to use the settings of the program
language = None
# size of the GUI, e.g. 1.5 or 2, None to use the settings of the program
scaling = None

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = QMainWindow()
    my_gui = MRTCalibrationToolbox(window, language, scaling=scaling)
    sys.exit(app.exec())
