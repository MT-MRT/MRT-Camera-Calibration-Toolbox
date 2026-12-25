import tkinter as tk

from toolboxClass import MRTCalibrationToolbox

# 'en' or 'de'
language = "en"
# size of the GUI, e.g. 1.5 or 2, None to adapt it to the screen
scaling = None

if __name__ == "__main__":
    root = tk.Tk()
    root.wait_visibility()
    root.grab_set()
    my_gui = MRTCalibrationToolbox(root, language, scaling=scaling)
    root.mainloop()
