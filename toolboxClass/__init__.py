from toolboxClass import (
    _GUI,
    _Actions,
    _Calibration,
    _Delete,
    _Export,
    _Language,
    _Load,
    _Plot,
    _Popups,
    _Report,
    _Scene,
    _Session,
    _Update,
)
from toolboxClass.miscTools.qt_plugins import remove_opencv_qt_paths, restore_library_path
from toolboxClass.miscTools.scaling import apply_scaling, automatic_scaling
from toolboxClass.miscTools.settings import LANGUAGES, load_settings, load_theme
from toolboxClass.miscTools.theme import apply_theme

remove_opencv_qt_paths()
restore_library_path()


class MRTCalibrationToolbox(
    _GUI.Mixin,
    _Actions.Mixin,
    _Load.Mixin,
    _Popups.Mixin,
    _Session.Mixin,
    _Update.Mixin,
    _Calibration.Mixin,
    _Plot.Mixin,
    _Scene.Mixin,
    _Export.Mixin,
    _Report.Mixin,
    _Delete.Mixin,
    _Language.Mixin,
):
    def __init__(self, master, *args, scaling=None, **kwargs):
        """Create the GUI in a main window and show it.

        Args:
            master: Empty QMainWindow.
            args: Language, 'en' or 'de', the saved one by default.
            scaling: Size of the GUI, None for the saved one. Without a saved
                     size it is adapted to the screen.
        """
        self.master = master
        self.popup = None
        saved_language, saved_scaling = load_settings()
        scaling = scaling or saved_scaling
        if args and args[0] in LANGUAGES:
            self.language = args[0]
        else:
            self.language = saved_language or "en"
        self.set_language()
        # For two screens, divide by corresponding factor 2
        w = master.screen().size().width()
        h = master.screen().size().height()
        if w / h == 32 / 9:
            w /= 2
        self.screen_width = w
        self.screen_height = h
        # size of the GUI, None to adapt it to the screen
        self.scaling = scaling or automatic_scaling(w, h)
        apply_theme(load_theme())
        apply_scaling(master, self.scaling, keep_larger_fonts=not scaling)
        master.setWindowTitle(self._("MRT Camera Calibration Toolbox"))
        self.initialize_GUI_variables()
        self.initializeVariables()
        self.reset_camera_parameters()
        self.reset_error()
        self.initUI()
        self.traces_GUI()
        self.updateCameraParametersGUI()
        master.show()
        self.add_session_popup()
