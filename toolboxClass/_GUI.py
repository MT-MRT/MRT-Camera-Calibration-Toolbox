import logging
import os

from matplotlib.figure import Figure
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QFont, QFontMetrics, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from toolboxClass.miscTools.scaling import REFERENCE_DPI, scaled_font
from toolboxClass.miscTools.variables import FloatVariable, IntVariable, Variable
from toolboxClass.miscTools.widgets import (
    ChartCanvas,
    ImageList,
    ImagePanel,
    VariableComboBox,
    VariableLabel,
    push_button,
)
from toolboxClass.pattern_functions import (
    create_asymmetric_grid_pattern,
    create_chessboard_pattern,
    create_symmetric_grid_pattern,
)

logging.basicConfig(level=logging.ERROR)

# size of the image panels without scaling
DEFAULT_WIDTH = 320
DEFAULT_HEIGHT = 240
# smallest height of a chart without scaling
MIN_CHART_HEIGHT = 110
# width of the list of images without scaling
BROWSER_WIDTH = 160
# font size of the calculated parameters compared to other texts
PARAMETER_FONT = 0.85
# font size of the titles above the parameters compared to the parameters
TITLE_FONT = 1.2
# space between sections of the parameters without scaling
SECTION_SPACE = 6
# reserves space for the parameters
WIDEST_NUMBER = "-0000.000"
# column of the standard deviations
SD_COLUMN = 2
# color of the standard deviations and the selected bars
HIGHLIGHT = "#9a1046"
# waiting time before the images are drawn in a new size, in ms
RESIZE_DELAY = 50
# independent of the folder in which the toolbox is started
ICONS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "icons")


class Mixin:
    def initializeVariables(self):
        """Function to define variables to reinitialize when a session is deleted."""
        # total number of cameras
        self.n_cameras = 0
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
        # coordinates variable for moving features
        self.new_coord_feature = [[], []]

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
            # Enable tab for original image, disabled by a session with text
            self.tabControl[0].setTabEnabled(0, True)
        else:
            self.valid_files = [".txt"]
            self.ftypes = self._("Text files") + " (*.txt)"
            # Disable tab for original image
            self.tabControl[0].setTabEnabled(0, False)

        self.m_stereo = self.mode_stereo.get()

        self.popup.close()

        self.btn_start.setEnabled(False)  # disable add session button
        self.btn_add_folder.setEnabled(True)  # enable adding images per folder
        self.btn_zoom_more.setEnabled(False)  # disable zoom in button
        self.btn_zoom_less.setEnabled(False)  # disable zoom out button
        self.btn_locate.setEnabled(False)  # disable locate button
        self.btn_play.setEnabled(False)  # disable run calibration button
        self.btn_delete.setEnabled(True)  # enable delete session button
        self.btn_settings.setEnabled(True)  # enable settings button
        self.btn_target.setEnabled(True)  # enable show target button
        self.btn_export.setEnabled(False)  # disable export button
        self.btn_export2.setEnabled(False)  # disable export button

        if self.m_stereo:
            self.n_cameras = 2
            # disable adding images per file button
            self.btn_add_file.setEnabled(False)
            # set GUI for two camera
            self.show_second_camera(True)
            # Enable tab for extrinsic Reprojection
            self.tabControl[0].setTabEnabled(len(self.list_panel[0]) - 1, True)
        else:
            self.n_cameras = 1
            # set GUI for one camera
            self.show_second_camera(False)
            self.btn_add_file.setEnabled(True)  # enable adding per file
            # Disable tab for extrinsic Reprojection
            self.tabControl[0].setTabEnabled(len(self.list_panel[0]) - 1, False)

    def traces_GUI(self):
        """Function to trace all the changes of the variables."""
        # link changes in number of poses for updating function
        self.n_total.changed.connect(self.update_added_deleted)
        # link changes in width and height to plotting function
        self.pattern_type.changed.connect(self.pattern_default)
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

    def load_icon(self, name):
        """Function to load an icon in the size of the scaled GUI."""
        ratio = self.master.devicePixelRatioF()
        pixmap = QPixmap(os.path.join(ICONS, name + ".png"))
        pixmap = pixmap.scaled(
            pixmap.size() * self.scaling * ratio,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        pixmap.setDevicePixelRatio(ratio)
        return pixmap

    def add_tool_button(self, icon, command, hint, enabled=False, checkable=False):
        """Function to add a button with an icon to the toolbar."""
        button = QToolButton()
        pixmap = self.load_icon(icon)
        button.setIcon(QIcon(pixmap))
        button.setIconSize(pixmap.deviceIndependentSize().toSize())
        button.setEnabled(enabled)
        button.setCheckable(checkable)
        button.clicked.connect(lambda: command())
        self.add_hint(button, hint)
        self.toolbar_layout.addWidget(button)
        return button

    def create_toolbar(self):
        """Function to create the buttons above the images."""
        self.toolbar = QWidget()
        layout = QHBoxLayout(self.toolbar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.toolbar_layout = layout

        self.btn_start = self.add_tool_button(
            "plus", self.add_session_popup, self._("Start a new session."), enabled=True
        )
        self.btn_add_file = self.add_tool_button(
            "open", lambda: self.add_file("p"), self._("Adding single image files.")
        )
        self.btn_add_folder = self.add_tool_button(
            "folder", lambda: self.add_file("f"), self._("Adding image files of a folder.")
        )
        self.btn_zoom_more = self.add_tool_button(
            "zoommore",
            lambda: self.select_tool(self.btn_zoom_more),
            self._("Activate zoom-in function for images."),
            checkable=True,
        )
        self.btn_zoom_less = self.add_tool_button(
            "zoomless",
            lambda: self.select_tool(self.btn_zoom_less),
            self._("Activate zoom-out function for images."),
            checkable=True,
        )
        self.btn_move_feature = self.add_tool_button(
            "movefeature",
            lambda: self.select_tool(self.btn_move_feature),
            self._("Activate moving a feature of the selected image."),
            checkable=True,
        )
        # both are only visible while moving a feature
        self.select_feature = VariableComboBox(self.index_corner)
        self.add_hint(
            self.select_feature,
            self._("Number of the feature to move. Click on its new position in the image."),
        )
        self.btn_change_feature = push_button(self._("Change"), self.popupmsg_changes)
        self.add_hint(self.btn_change_feature, self._("Apply the new position of the feature."))
        for widget in (self.select_feature, self.btn_change_feature):
            widget.hide()
            layout.addWidget(widget)
        self.btn_locate = self.add_tool_button(
            "locate",
            lambda: self.select_tool(self.btn_locate),
            self._("Activate locating image by click"),
            checkable=True,
        )
        self.btn_play = self.add_tool_button(
            "play", self.play_popup, self._("Start a calibration run.")
        )
        self.btn_delete = self.add_tool_button(
            "delete", self.popupmsg_deleting, self._("Delete the active session.")
        )
        self.btn_settings = self.add_tool_button(
            "settings", self.popup_configuration, self._("Set different calibration flags.")
        )
        self.btn_target = self.add_tool_button(
            "target", self.target_popup, self._("Show the configured target.")
        )
        self.btn_export = self.add_tool_button(
            "export", self.exportCalibrationParameters, self._("Export the mean parameters.")
        )
        self.btn_export2 = self.add_tool_button(
            "exportall",
            self.exportCalibrationParametersIteration,
            self._("Export the parameters of every subsample."),
        )
        layout.addStretch(1)
        # only one of them can be active
        self.tools = [
            self.btn_zoom_more,
            self.btn_zoom_less,
            self.btn_move_feature,
            self.btn_locate,
        ]

    def create_browser(self):
        """Function to create the list of the images."""
        self.frm_browser = QWidget()
        layout = QVBoxLayout(self.frm_browser)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(self._("Data Browser")), 0, Qt.AlignmentFlag.AlignHCenter)
        self.listbox = ImageList()
        self.listbox.setFixedWidth(round(BROWSER_WIDTH * self.scaling))
        self.listbox.selected.connect(self.updateSelection)
        layout.addWidget(self.listbox)
        self.add_hint(
            self.frm_browser,
            self._(
                "The data browser shows all images used for calibration. To see an "
                "image on the right, click on its name in the list."
            ),
        )

    def create_image_tabs(self, j):
        """Function to create the tabs with the images of camera j."""
        tabs = [
            (self._("Original"), self._("The original image is shown here.")),
            (self._("Features"), self._("The detected calibration target is shown here.")),
            (
                self._("Cloud Map"),
                self._(
                    "The distribution of the features over all images are shown here. Dark "
                    "blue areas mean that the target was never in this image region."
                ),
            ),
            (
                self._("Intrinsic"),
                self._(
                    "The detected calibration target is shown here. After the calibration, "
                    "the target reprojection is drawn in additionally."
                ),
            ),
            (
                self._("Extrinsic"),
                self._(
                    "The detected calibration target is shown here. After the calibration, "
                    "the target reprojection from the view of the other camera is drawn in "
                    "additionally."
                ),
            ),
        ]
        self.tabControl.append(QTabWidget())
        self.list_panel.append([])
        for name, hint in tabs:
            panel = ImagePanel(*self.panel_size[j])
            panel.clicked.connect(lambda x, y: self.click_to_zoom(x, y, j))
            panel.scrolled.connect(self.scroll_to_zoom)
            panel.resized.connect(self.resize_timer.start)
            self.add_hint(panel, hint)
            self.list_panel[j].append(panel)
            self.tabControl[j].addTab(panel, name)

    def create_parameters(self, title, sections, hint):
        """Function to create a frame showing parameters.

        Args:
            title: Cells of the first row, the title and the names of the columns.
            sections: List of (heading, rows), separated by lines. The cells of
                      the rows are names, variables or empty texts.
            hint: Text shown while the mouse is over the frame.
        """
        font = scaled_font(QApplication.font(), PARAMETER_FONT)
        bold_font = QFont(font)
        bold_font.setBold(True)
        title_font = scaled_font(bold_font, TITLE_FONT)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        space = round(SECTION_SPACE * self.scaling)

        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        grid = QGridLayout()
        grid.setHorizontalSpacing(space)
        grid.setVerticalSpacing(2 * space // 3)

        def add_text(text, row, column, font, *args):
            label = QLabel(text)
            label.setFont(font)
            grid.addWidget(label, row, column, *args)
            return label

        n_columns = max(len(cells) for _, rows in sections for cells in rows)
        add_text(title[0], 0, 0, title_font, 1, n_columns if len(title) == 1 else 1)
        for q, name in enumerate(title[1:], 1):
            label = add_text(name, 0, q, bold_font, right)
            if q == SD_COLUMN:
                label.setStyleSheet("color: %s;" % HIGHLIGHT)
        i = 1
        for heading, rows in sections:
            line = QFrame()
            line.setFrameShape(QFrame.Shape.HLine)
            line.setFrameShadow(QFrame.Shadow.Sunken)
            line.setFixedHeight(2 * space)
            grid.addWidget(line, i, 0, 1, n_columns)
            add_text(heading, i + 1, 0, bold_font, 1, n_columns)
            i += 2
            for cells in rows:
                for q, content in enumerate(cells):
                    if isinstance(content, Variable):
                        label = VariableLabel(content)
                        label.setFont(font)
                        # same decimals and right aligned, to compare the numbers
                        label.setAlignment(right)
                        # keep the size of the frame when results are shown
                        label.setMinimumWidth(QFontMetrics(font).horizontalAdvance(WIDEST_NUMBER))
                        if q == SD_COLUMN and len(title) > SD_COLUMN:
                            label.setStyleSheet("color: %s;" % HIGHLIGHT)
                        grid.addWidget(label, i, q)
                    elif content:
                        add_text(content, i, q, font)
                i += 1
        # keep the rows of the parameters together in a larger window
        layout = QVBoxLayout(frame)
        layout.addLayout(grid)
        layout.addStretch(1)
        self.add_hint(frame, hint)
        return frame

    def create_intrinsics(self, j, hint):
        """Function to create the frame with the intrinsics of camera j."""
        return self.create_parameters(
            [self._("Camera %d") % (j + 1), self._("Mean"), "SD"],
            [
                (
                    self._("Camera matrix (px)"),
                    [
                        ["fx", self.fx[j], self.sd_fx[j]],
                        ["fy", self.fy[j], self.sd_fy[j]],
                        ["cx", self.cx[j], self.sd_cx[j]],
                        ["cy", self.cy[j], self.sd_cy[j]],
                    ],
                ),
                (
                    self._("Distortion coefficients"),
                    [
                        ["k1", self.k1[j], self.sd_k1[j]],
                        ["k2", self.k2[j], self.sd_k2[j]],
                        ["k3 (p1)", self.k3[j], self.sd_k3[j]],
                        ["k4 (p2)", self.k4[j], self.sd_k4[j]],
                        ["k5 (k3)", self.k5[j], self.sd_k5[j]],
                    ],
                ),
                (self._("Reprojection error (px)"), [["RMS", self.rms_text[j]]]),
            ],
            hint,
        )

    def create_extrinsics(self, hint):
        """Function to create the frame with the pose between the cameras."""
        return self.create_parameters(
            [self._("Camera 1 \u2192 camera 2")],
            [
                (self._("Rotation matrix"), self.R_text),
                (
                    self._("Translation vector (mm)"),
                    [[name, "", t] for name, t in zip("xyz", self.T_text)],
                ),
                (self._("Reprojection error (px)"), [["RMS", "", self.rms_text[2]]]),
            ],
            hint,
        )

    def create_charts(self):
        """Function to create the error charts, two for each camera."""
        # event for the bars bases on:
        # https://matplotlib.org/users/event_handling.html
        # Draggable rectangle exercise
        xlabel_names = [self._("Images"), self._("Features")]
        title_names = [self._("RMS Reprojection Error"), self._("Pixel Distance Error")]
        dpi = round(REFERENCE_DPI * self.scaling)
        figsize = (self.screen_width / dpi * 0.45, (self.screen_height - 25) / dpi * 0.25)
        for i in range(2):
            for j in range(2):
                figure = Figure(figsize=figsize, dpi=dpi)
                self.f[i].append(figure)
                self.ax[i].append(figure.add_subplot(111))
                canvas = ChartCanvas(figure, round(MIN_CHART_HEIGHT * self.scaling))
                self.bar[i].append(canvas)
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

    def initUI(self):
        """Function to create the main window.

        Creates toolbar, data browser, panel of tabs of images, error charts
        and calculated parameters visualization.
        """
        # the images are drawn once after the size of the window was changed
        self.resize_timer = QTimer(self.master)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.setInterval(RESIZE_DELAY)
        self.resize_timer.timeout.connect(self.redraw_resized)

        self.create_toolbar()
        self.create_browser()
        # tabs with the panels of each camera, the panels are
        # original, features, cloud map, intrinsic and extrinsic
        self.tabControl = []
        self.list_panel = []
        for j in range(2):
            self.create_image_tabs(j)
        self.frm_intrinsics = [
            self.create_intrinsics(
                0,
                self._("Mean results and the standard deviation of the first cameras intrinsics."),
            ),
            self.create_intrinsics(
                1,
                self._("Mean results and the standard deviation of the second cameras intrinsics."),
            ),
        ]
        self.frm_extrinsics = self.create_extrinsics(
            self._("Mean results and the standard deviation of the stereo extrinsics.")
        )
        self.create_charts()

        # only pictures and charts use the space of a larger window
        cameras = QHBoxLayout()
        cameras.addWidget(self.tabControl[0], 1)
        cameras.addWidget(self.frm_intrinsics[0])
        cameras.addWidget(self.frm_extrinsics)
        cameras.addWidget(self.frm_intrinsics[1])
        cameras.addWidget(self.tabControl[1], 1)
        results = QVBoxLayout()
        results.addLayout(cameras, 2)
        charts = QVBoxLayout()
        charts.setSpacing(0)
        for canvases in self.bar:
            row = QHBoxLayout()
            row.setSpacing(0)
            for canvas in canvases:
                row.addWidget(canvas, 1)
            charts.addLayout(row, 1)
        results.addLayout(charts, 1)
        content = QHBoxLayout()
        content.addWidget(self.frm_browser)
        content.addLayout(results, 1)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.toolbar)
        layout.addLayout(content, 1)
        self.master.setCentralWidget(central)

        # set GUI for one camera
        self.show_second_camera(False)
        # Binding keyboard events with toolbar functions
        for key, command in (
            ("Del", self.del_single),
            ("Alt+F4", self.master.close),
            ("F5", self.btn_play.click),
            ("Ctrl+F", self.export_features),  # functionality not in toolbar
        ):
            shortcut = QShortcut(QKeySequence(key), self.master)
            shortcut.activated.connect(lambda command=command: command())

    def show_second_camera(self, visible):
        """Function to adjust the main window to one or two cameras."""
        # extrinsics, intrinsics, pictures and graphics of the second camera
        for widget in (
            self.frm_extrinsics,
            self.frm_intrinsics[1],
            self.tabControl[1],
            self.bar[0][1],
            self.bar[1][1],
        ):
            widget.setVisible(visible)
        self.enlarge_window()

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
