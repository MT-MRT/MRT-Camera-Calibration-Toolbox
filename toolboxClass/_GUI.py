import logging

from matplotlib.figure import Figure
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from toolboxClass.fixed_functions import DISTORTION, GROUPS, PARAMETERS
from toolboxClass.miscTools.scaling import REFERENCE_DPI, scaled_font
from toolboxClass.miscTools.theme import ThemeWatcher, style_axes
from toolboxClass.miscTools.variables import FloatVariable, IntVariable, Variable
from toolboxClass.miscTools.widgets import (
    ChartCanvas,
    ImageList,
    ImagePanel,
    ParameterTable,
    ProportionalSplitter,
    VerticalScrollArea,
)
from toolboxClass.partial_functions import are_valid_dots
from toolboxClass.pattern_functions import (
    create_asymmetric_grid_pattern,
    create_chessboard_pattern,
    create_symmetric_grid_pattern,
)

logging.basicConfig(level=logging.ERROR)

# size of the image panels without scaling
DEFAULT_WIDTH = 320
DEFAULT_HEIGHT = 240
# smallest size of a chart without scaling
MIN_CHART_SIZE = (270, 110)
# part of the height used by the images, the other one is used by the charts
IMAGE_PROPORTION = 0.6
# width of the list of images without scaling
BROWSER_WIDTH = 160
# font size of the calculated parameters compared to other texts
PARAMETER_FONT = 0.85
# space between sections of the parameters without scaling
SECTION_SPACE = 6
# waiting time before the images are drawn in a new size, in ms
RESIZE_DELAY = 50


class Mixin:
    def initializeVariables(self):
        """Function to define variables to reinitialize when a session is deleted."""
        # total number of cameras
        self.n_cameras = 0
        # results which can be exported
        self.can_export = False
        self.can_export_all = False
        # size for each camera, used for internal functions
        self.size = [None, None]
        # 3d points in real world space
        self.objpoints = [[], []]
        # 2d points in image plane
        self.imgpoints = [[], []]
        # 3d points for pattern type
        self.object_pattern = None

        # bool to indicate if any image was deleted after calibration
        self.update = False

        # GUI related variables
        self.imscale = 1.0
        self.delta = 0.75
        self.scale = 1.0
        self.x = None
        self.y = None
        self.zoomhandler = 0

        # popup related variables
        self.l_error = None  # label for input errors
        self.label_msg = {}  # labels for messages, by their position
        self.label_filenames = [None, None, None]
        self.lb_time = None  # label for time
        self.progbar = None
        self.c_pattern = None  # canvas

        # process variables
        self.heat_map = [None, None]
        self.img = [[[], [], [], [], [], []], [[], [], [], [], [], []]]
        self.index.set(-1)
        self.index_corner.set(0)
        self.paths = [[], []]
        self.img_original = [[], []]
        self.detected_features = [[], []]
        # total number of images (couple of images for the stereo mode)
        self.n_total.set(0)

        self.p_width = None
        self.p_height = None
        self.p_length = None
        # only a part of the target has to be visible
        self.m_partial = False
        # squares (column, row) of the target with a dot, empty when unknown
        self.target_dots = set()
        self.m_stereo = True

        # bar chart variables
        self.dr = [[], []]

        # variable for selecting nearest image per click function
        # (one list for each camera)
        self.polygons = [[], []]

        # variable for importing files
        self.continue_importing = True
        self.ftypes = None
        self.valid_files = None

        # array for all calibrations
        self.fx_array = []
        self.fy_array = []
        self.cx_array = []
        self.cy_array = []
        self.k1_array = []
        self.k2_array = []
        self.k3_array = []
        self.k4_array = []
        self.k5_array = []
        self.R_array = []
        self.T_array = []
        self.RMS_array = []
        self.samples = None
        # paths of the images used for these calibrations
        self.samples_paths = [[], []]
        # settings of the calibration with the current results
        self.calibration_info = None
        # coordinates variable for moving features
        self.new_coord_feature = [[], []]
        # the fixed values belong to the cameras of a session
        for j in range(2):
            for name, variable in self.fixed_values[j].items():
                variable.set("0" if name in DISTORTION else "")
            for variable in self.fix_group[j].values():
                variable.set(False)

    def initialize_GUI_variables(self):
        """Function to initialize GUI related variables at the beginning."""
        # current size (width, height) of the image panels of each camera
        size = (round(DEFAULT_WIDTH * self.scaling), round(DEFAULT_HEIGHT * self.scaling))
        self.panel_size = [size, size]
        # position of the (zoomed) image of each camera in its panels
        self.image_offset = [(0, 0), (0, 0)]
        # total images
        self.n_total = IntVariable()
        # pattern feature variables
        self.pattern_type = Variable()
        self.pattern_load = Variable()
        self.pattern_width = IntVariable()
        self.pattern_height = IntVariable()
        self.feature_distance = FloatVariable()
        self.mode_stereo = Variable(False)
        self.partial_target = Variable(False)
        # image features variables
        self.image_width = IntVariable()
        self.image_height = IntVariable()
        # trace for update picture
        self.index = IntVariable()
        self.index_corner = IntVariable()
        # method for calibration variable
        self.how_to_calibrate = Variable()
        self.how_to_calibrate.set(self._("Clustering calculation"))
        # loading parameters from file variables
        self.load_files = [None, None, None]
        self.l_load_files = [None, None, None]
        # calculation from clusters variables
        self.c_r = IntVariable()
        self.c_k = IntVariable()
        # bar chart variables
        self.f = [[], []]
        self.ax = [[], []]
        self.bar = [[], []]
        # flags for camera calibrations
        self.p_intrinsics_guess = Variable(False)
        self.p_fix_point = Variable(False)
        self.p_fix_ratio = Variable(False)
        self.p_zero_tangent_distance = Variable(False)
        self.p_fix_k1 = Variable(False)
        self.p_fix_k2 = Variable(False)
        self.p_fix_k3 = Variable(False)
        # fixed intrinsic parameters of each camera, "" for a missing value
        self.fixed_values = [{n: FloatVariable("") for n in PARAMETERS} for _ in range(2)]
        self.fix_group = [{g: Variable(False) for g in GROUPS} for _ in range(2)]
        # Variables for intrinsic and extrinsic parameters visualization
        # camera parameters
        self.fx = [Variable(), Variable()]
        self.fy = [Variable(), Variable()]
        self.cx = [Variable(), Variable()]
        self.cy = [Variable(), Variable()]
        # distortion parameters
        self.k1 = [Variable(), Variable()]
        self.k2 = [Variable(), Variable()]
        self.k3 = [Variable(), Variable()]
        self.k4 = [Variable(), Variable()]
        self.k5 = [Variable(), Variable()]
        # Rotation and translation matrix
        self.R_text = [
            [Variable(), Variable(), Variable()],
            [Variable(), Variable(), Variable()],
            [Variable(), Variable(), Variable()],
        ]
        self.T_text = [Variable(), Variable(), Variable()]
        # shortest distance between the cameras
        self.distance_text = Variable()
        # the same rotation as angles around the x, y and z axis
        self.euler_text = [Variable(), Variable(), Variable()]
        # largest distance shown in the 3D view and whether targets are shown at the markers
        self.scene_range = Variable(self._("Automatic"))
        self.scene_markers = Variable(True)
        # rms error
        self.rms_text = [Variable(), Variable(), Variable()]
        # standard deviations
        # camera parameters
        self.sd_fx = [Variable(), Variable()]
        self.sd_fy = [Variable(), Variable()]
        self.sd_cx = [Variable(), Variable()]
        self.sd_cy = [Variable(), Variable()]
        # distortion parameters
        self.sd_k1 = [Variable(), Variable()]
        self.sd_k2 = [Variable(), Variable()]
        self.sd_k3 = [Variable(), Variable()]
        self.sd_k4 = [Variable(), Variable()]
        self.sd_k5 = [Variable(), Variable()]

    def add_session(self):
        """
        Function to add session after the given parameters are correct.

        Creates object_pattern according to the selected pattern type
        Enables and disables the corresponding buttons
        Adjust the GUI for a single/stereo mode.
        """
        if self._("Images") in self.pattern_load.get():
            for j in range(3):
                if self.label_msg[j].text():
                    return
        else:
            for j in range(3, 5):
                if self.label_msg[j].text():
                    return
            # if 3d points aren't initialized
            if self.object_pattern is None:
                return
            elif not self.object_pattern.any():
                return

        self.m_partial = self.is_partial_selected()
        if self.m_partial and self.target_dots and not are_valid_dots(self.target_dots):
            return

        # checks
        if self._("Images") in self.pattern_load.get():
            # creates object from Chessboard pattern
            if (
                self._("Chessboard") in self.pattern_type.get()
                or self._("Chessboard SB") in self.pattern_type.get()
            ):
                self.object_pattern = create_chessboard_pattern(
                    self.p_width, self.p_height, self.f_distance
                )
            # creates object from Grid pattern
            elif self._("Asymmetric Grid") in self.pattern_type.get():
                self.object_pattern = create_asymmetric_grid_pattern(
                    self.p_width, self.p_height, self.f_distance
                )
            # returns for led pattern (not yet implemented)
            elif self._("Symmetric Grid") in self.pattern_type.get():
                self.object_pattern = create_symmetric_grid_pattern(
                    self.p_width, self.p_height, self.f_distance
                )

            # set default image type
            self.valid_files = [".jpg", ".png"]
            self.ftypes = self._("All image files") + " (*.jpg *.png)"
        else:
            self.valid_files = [".txt"]
            self.ftypes = self._("Text files") + " (*.txt)"

        self.m_stereo = self.mode_stereo.get()

        self.popup.close()

        if self.m_stereo:
            self.n_cameras = 2
            # set GUI for two camera
            self.show_second_camera(True)
        else:
            self.n_cameras = 1
            # set GUI for one camera
            self.show_second_camera(False)
        self.update_actions()

    def traces_GUI(self):
        """Function to trace all the changes of the variables."""
        # link changes in number of poses for updating function
        self.n_total.changed.connect(self.update_added_deleted)
        self.n_total.changed.connect(self.update_actions)
        # link changes in width and height to plotting function
        self.pattern_type.changed.connect(self.pattern_default)
        # the position of the dots is only valid for one target
        for variable in (self.pattern_type, self.pattern_width, self.pattern_height):
            variable.changed.connect(self.clear_dots)
        self.partial_target.changed.connect(self.check_errors_and_plot)
        for variable in (
            self.image_width,
            self.image_height,
            self.pattern_width,
            self.pattern_height,
            self.feature_distance,
        ):
            variable.changed.connect(self.check_errors_and_plot)
        # link changes in selected pose to update GUI
        self.index.changed.connect(self.update_index_corner)
        # camera parameters
        self.fx[0].changed.connect(self.updatePicture)
        # link changes when selecting index
        self.select_feature.textActivated.connect(self.update_index_corner)

    def create_browser(self):
        """Function to create the list of the images."""
        self.frm_browser = QWidget()
        layout = QVBoxLayout(self.frm_browser)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(self._("Data Browser")), 0, Qt.AlignmentFlag.AlignHCenter)
        self.listbox = ImageList(round(BROWSER_WIDTH * self.scaling))
        self.listbox.selected.connect(self.updateSelection)
        layout.addWidget(self.listbox)
        self.add_hint(
            self.frm_browser,
            self._(
                "The data browser shows all images used for calibration. To see an "
                "image on the right, click on its name in the list."
            ),
        )

    def create_image_tabs(self):
        """Function to create the tabs, each one shows the images of both cameras."""
        self.tabs = QTabWidget()
        # panels of each camera: original, features, cloud map, intrinsic and extrinsic
        self.list_panel = [[], []]
        # the panels with the name of the camera above
        self.camera_frames = [[], []]
        self.camera_names = []
        for name, hint in self.views[:-1]:
            page = QWidget()
            row = QHBoxLayout(page)
            row.setContentsMargins(0, 0, 0, 0)
            for j in range(2):
                panel = ImagePanel(*self.panel_size[j])
                panel.clicked.connect(lambda x, y, j=j: self.click_to_zoom(x, y, j))
                panel.scrolled.connect(self.scroll_to_zoom)
                panel.resized.connect(self.resize_timer.start)
                self.add_hint(panel, hint)
                self.list_panel[j].append(panel)
                label = QLabel(self._("Camera %d") % (j + 1))
                self.camera_names.append(label)
                frame = QWidget()
                column = QVBoxLayout(frame)
                column.setContentsMargins(0, 0, 0, 0)
                column.setSpacing(0)
                column.addWidget(label, 0, Qt.AlignmentFlag.AlignHCenter)
                column.addWidget(panel, 1)
                self.camera_frames[j].append(frame)
                row.addWidget(frame, 1)
            self.tabs.addTab(page, name)
        self.create_scene()
        self.tabs.addTab(self.scene, self.views[-1][0])
        self.tabs.currentChanged.connect(lambda i: self.act_views[i].setChecked(True))
        self.tabs.currentChanged.connect(self.update_scene)

    def create_results(self):
        """Function to create the tables with the calculated parameters."""
        font = scaled_font(QApplication.font(), PARAMETER_FONT)
        space = round(SECTION_SPACE * self.scaling)

        # name, mean and standard deviation of both cameras
        table = ParameterTable(font, space, highlighted=(2, 4), separated=(3,))
        table.grid.setColumnStretch(0, 1)
        table.add_title(self._("Camera %d") % 1, 1, 2)
        table.add_title(self._("Camera %d") % 2, 3, 2)
        table.add_row(["", *[self._("Mean"), "SD"] * 2], bold=True)

        def add_parameters(heading, rows):
            table.add_heading(heading)
            for name, *variables in rows:
                table.add_row([name, *[v[j] for j in range(2) for v in variables]])

        add_parameters(
            self._("Camera matrix (px)"),
            [
                ("fx", self.fx, self.sd_fx),
                ("fy", self.fy, self.sd_fy),
                ("cx", self.cx, self.sd_cx),
                ("cy", self.cy, self.sd_cy),
            ],
        )
        add_parameters(
            self._("Distortion coefficients"),
            [
                ("k1", self.k1, self.sd_k1),
                ("k2", self.k2, self.sd_k2),
                ("k3 (p1)", self.k3, self.sd_k3),
                ("k4 (p2)", self.k4, self.sd_k4),
                ("k5 (k3)", self.k5, self.sd_k5),
            ],
        )
        table.add_heading(self._("Reprojection error (px)"))
        table.add_row(["RMS", self.rms_text[0], "", self.rms_text[1], ""])
        table.add_note(self._("fixed: not changed by the calibration"))
        self.frm_intrinsics = table
        self.add_hint(
            table, self._("Mean results and the standard deviation (SD) of the intrinsics.")
        )

        table = ParameterTable(font, space)
        for column in range(3):
            table.grid.setColumnStretch(column, 1)
        table.add_title(self._("Camera 1 \u2192 camera 2"), 0, 3)
        table.add_heading(self._("Rotation matrix"))
        for row in self.R_text:
            table.add_row(row)
        table.add_heading(self._("Euler angles (\u00b0)"))
        table.add_row(["x", "y", "z"], bold=True)
        table.add_row(self.euler_text)
        table.add_heading(self._("Translation vector (mm)"))
        table.add_row(["x", "y", "z"], bold=True)
        table.add_row(self.T_text)
        table.add_row([self._("Camera distance |T|"), "", self.distance_text])
        table.add_heading(self._("Reprojection error (px)"))
        table.add_row(["RMS", "", self.rms_text[2]])
        table.add_note(self._("fixed: not changed by the calibration"))
        self.frm_extrinsics = table
        self.add_hint(
            table,
            self._(
                "Mean results of the stereo extrinsics, they transform points of camera 1 to "
                "camera 2: X2 = R X1 + T.\nThe Euler angles describe the same rotation: first "
                "around the fixed x axis, then y, then z (R = Rz Ry Rx)."
            ),
        )

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(self.frm_intrinsics)
        layout.addSpacing(2 * space)
        layout.addWidget(self.frm_extrinsics)
        layout.addStretch(1)
        # scrolled when the window is not high enough
        self.frm_results = VerticalScrollArea(content)

    def create_charts(self):
        """Function to create the error charts, two for each camera."""
        # event for the bars bases on:
        # https://matplotlib.org/users/event_handling.html
        # Draggable rectangle exercise
        xlabel_names = [self._("Images"), self._("Features")]
        title_names = [self._("RMS Reprojection Error"), self._("Pixel Distance Error")]
        dpi = round(REFERENCE_DPI * self.scaling)
        figsize = (self.screen_width / dpi * 0.36, (self.screen_height - 25) / dpi * 0.25)
        for i in range(2):
            for j in range(2):
                figure = Figure(figsize=figsize, dpi=dpi)
                self.f[i].append(figure)
                self.ax[i].append(figure.add_subplot(111))
                canvas = ChartCanvas(figure, *[round(m * self.scaling) for m in MIN_CHART_SIZE])
                self.bar[i].append(canvas)
                style_axes(self.ax[i][j])
                self.ax[i][j].set_title(title_names[i], fontsize=10)
                self.ax[i][j].set_xlabel(xlabel_names[i], fontsize=7)
                self.ax[i][j].set_ylabel(self._("Pixels"), fontsize=7)
                figure.tight_layout()  # Adjust size
                # adjust the borders when the window is resized
                canvas.mpl_connect("resize_event", lambda e: e.canvas.figure.tight_layout())
                # creating click event over the figures
                canvas.mpl_connect("button_press_event", lambda e, a=i, b=j: self.on_press(e, a, b))
        self.add_hint(
            self.bar[0][0],
            self._(
                "RMS Diagramm over all images of the first camera. To view an image, "
                "select its error block."
            ),
        )
        self.add_hint(
            self.bar[0][1],
            self._(
                "RMS Diagramm over all images of the second camera. To view an image, "
                "select its error block."
            ),
        )
        for canvas in self.bar[1]:
            self.add_hint(
                canvas,
                self._(
                    "Pixel distance error of the above selected image over all of its "
                    "features. By selecting an error block, the feature is higlighted in "
                    "the intrinsic and extrinsic tab."
                ),
            )
        self.frm_charts = QWidget()
        layout = QVBoxLayout(self.frm_charts)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        for canvases in self.bar:
            row = QHBoxLayout()
            row.setSpacing(0)
            for canvas in canvases:
                row.addWidget(canvas, 1)
            layout.addLayout(row, 1)

    def initUI(self):
        """Function to create the main window.

        Creates menus and toolbar. The data browser is on the left, the images and
        error charts are in the center and the calculated parameters on the right.
        """
        # the images are drawn once after the size of the window was changed
        self.resize_timer = QTimer(self.master)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.setInterval(RESIZE_DELAY)
        self.resize_timer.timeout.connect(self.redraw_resized)

        self.create_actions()
        self.create_menus()
        self.create_toolbar()
        self.create_status_bar()
        self.create_browser()
        self.create_image_tabs()
        self.create_results()
        self.create_charts()

        # the user can move the borders between the areas,
        # only images and charts use the space of a larger window
        center = ProportionalSplitter(self.tabs, self.frm_charts, IMAGE_PROPORTION)
        self.areas = QSplitter(Qt.Orientation.Horizontal)
        for i, widget in enumerate((self.frm_browser, center, self.frm_results)):
            self.areas.addWidget(widget)
            self.areas.setStretchFactor(i, int(widget is center))
        self.areas.setChildrenCollapsible(False)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.areas)
        self.master.setCentralWidget(central)

        # set GUI for one camera
        self.show_second_camera(False)
        self.update_actions()
        self.theme_watcher = ThemeWatcher(self.master, self.update_theme)

    def show_second_camera(self, visible):
        """Function to adjust the main window to one or two cameras."""
        for widget in (
            self.frm_extrinsics,
            *self.camera_frames[1],
            *self.camera_names,
            self.bar[0][1],
            self.bar[1][1],
        ):
            widget.setVisible(visible)
        self.frm_intrinsics.show_columns((3, 4), visible)
        self.frm_results.adjust_width()
        self.enlarge_window()
        # no empty space besides the results
        left, center, right = self.areas.sizes()
        difference = right - self.frm_results.minimumWidth()
        if right and difference > 0:
            self.areas.setSizes([left, center + difference, right - difference])

    def enlarge_window(self):
        """Function to enlarge the window to the preferred size, but not beyond the screen."""
        if self.master.isMaximized() or self.master.isFullScreen():
            return
        size = self.master.size() if self.master.isVisible() else QSize(0, 0)
        available = self.master.screen().availableGeometry().size()
        self.master.resize(size.expandedTo(self.master.sizeHint().boundedTo(available)))

    def add_hint(self, widget, message):
        """Function to show a hint while the mouse is over the widget."""
        widget.setToolTip(message)
