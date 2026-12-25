import logging
import os
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageTk

import toolboxClass.miscTools.hint_label as hl
from toolboxClass.miscTools.scaling import FigureCanvas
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
        self.c_pattern = None  # canvas

        # process variables
        self.heat_map = [None, None]
        self.img = [[[], [], [], [], [], []], [[], [], [], [], [], []]]
        self.index.set(-1)
        self.index_corner.set(0)
        self.selection_anchor = -1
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

        self.my_hint_label = None

    def center(self):
        """Function to center popups and disable the main windows."""
        self.master.update_idletasks()
        width = self.popup.winfo_reqwidth()
        height = self.popup.winfo_reqheight()
        x = self.master.winfo_rootx() + (self.master.winfo_width() // 2) - (width // 2)
        y = self.master.winfo_rooty() + (self.master.winfo_height() // 2) - (height // 2)
        self.popup.geometry("+%d+%d" % (x, y))
        if self.master.winfo_viewable():
            self.popup.transient(self.master)
        if self.popup.state() != "normal":
            self.popup.deiconify()  # become visible now
            self.popup.wait_visibility()
            self.popup.grab_set()  # interact only with popup

    def load_icon(self, path):
        """Function to load an icon in the size of the scaled GUI."""
        with Image.open(path) as im:
            size = [round(s * self.scaling) for s in im.size]
            return ImageTk.PhotoImage(im.resize(size, Image.LANCZOS), master=self.master)

    def initialize_GUI_variables(self):
        """Function to initialize GUI related variables at the beginning."""
        # current size (width, height) of the image panels of each camera
        size = (round(DEFAULT_WIDTH * self.scaling), round(DEFAULT_HEIGHT * self.scaling))
        self.panel_size = [size, size]
        self.new_panel_size = [size, size]  # after resizing the window
        self.resize_timer = None
        # position of the (zoomed) image of each camera in its panels
        self.image_offset = [(0, 0), (0, 0)]
        # total images
        self.n_total = tk.IntVar()
        # pattern feature variables
        self.pattern_type = tk.StringVar()
        self.pattern_load = tk.StringVar()
        self.pattern_width = tk.IntVar()
        self.pattern_height = tk.IntVar()
        self.feature_distance = tk.DoubleVar()
        self.mode_stereo = tk.BooleanVar()
        # image features variables
        self.image_width = tk.IntVar()
        self.image_height = tk.IntVar()
        # trace for update picture
        self.index = tk.IntVar()
        self.index_corner = tk.IntVar()
        # method for calibration variable
        self.how_to_calibrate = tk.StringVar()
        self.how_to_calibrate.set(self._("Clustering calculation"))
        # loading parameters from file variables
        self.load_files = [None, None, None]
        self.l_load_files = [None, None, None]
        # calculation from clusters variables
        self.c_r = tk.IntVar()
        self.c_k = tk.IntVar()
        # bar chart variables
        self.f = [[], []]
        self.ax = [[], []]
        self.bar = [[], []]
        # flags for camera calibrations
        self.p_intrinsics_guess = tk.BooleanVar()
        self.p_fix_point = tk.BooleanVar()
        self.p_fix_ratio = tk.BooleanVar()
        self.p_zero_tangent_distance = tk.BooleanVar()
        self.p_fix_k1 = tk.BooleanVar()
        self.p_fix_k2 = tk.BooleanVar()
        self.p_fix_k3 = tk.BooleanVar()
        # Variables for intrinsic and extrinsic parameters visualization
        # camera parameters
        self.fx = [tk.StringVar(), tk.StringVar()]
        self.fy = [tk.StringVar(), tk.StringVar()]
        self.cx = [tk.StringVar(), tk.StringVar()]
        self.cy = [tk.StringVar(), tk.StringVar()]
        # distortion parameters
        self.k1 = [tk.StringVar(), tk.StringVar()]
        self.k2 = [tk.StringVar(), tk.StringVar()]
        self.k3 = [tk.StringVar(), tk.StringVar()]
        self.k4 = [tk.StringVar(), tk.StringVar()]
        self.k5 = [tk.StringVar(), tk.StringVar()]
        # Rotation and translation matrix
        self.R_tk = [
            [tk.StringVar(), tk.StringVar(), tk.StringVar()],
            [tk.StringVar(), tk.StringVar(), tk.StringVar()],
            [tk.StringVar(), tk.StringVar(), tk.StringVar()],
        ]
        self.T_tk = [tk.StringVar(), tk.StringVar(), tk.StringVar()]
        # rms error
        self.rms_tk = [tk.StringVar(), tk.StringVar(), tk.StringVar()]
        # standard deviations
        # camera parameters
        self.sd_fx = [tk.StringVar(), tk.StringVar()]
        self.sd_fy = [tk.StringVar(), tk.StringVar()]
        self.sd_cx = [tk.StringVar(), tk.StringVar()]
        self.sd_cy = [tk.StringVar(), tk.StringVar()]
        # distortion parameters
        self.sd_k1 = [tk.StringVar(), tk.StringVar()]
        self.sd_k2 = [tk.StringVar(), tk.StringVar()]
        self.sd_k3 = [tk.StringVar(), tk.StringVar()]
        self.sd_k4 = [tk.StringVar(), tk.StringVar()]
        self.sd_k5 = [tk.StringVar(), tk.StringVar()]
        # progress bar layout
        # Progressbar https://stackoverflow.com/questions/47896881/
        #                    progressbar-with-percentage-label
        self.style_pg = ttk.Style(self.master)
        # add label in the layout
        self.style_pg.layout(
            "text.Horizontal.TProgressbar",
            [
                (
                    "Horizontal.Progressbar.trough",
                    {
                        "children": [
                            ("Horizontal.Progressbar.pbar", {"side": "left", "sticky": "ns"})
                        ],
                        "sticky": "nswe",
                    },
                ),
                ("Horizontal.Progressbar.label", {"sticky": ""}),
            ],
        )

    def add_session(self):
        """
        Function to add session after the given parameters are correct.

        Creates object_pattern according to the selected pattern type
        Enables and disables the corresponding buttons
        Adjust the GUI for a single/stereo mode.
        """
        if self._("Images") in self.pattern_load.get():
            for j in range(3):
                if self.label_msg[j].cget("text"):
                    return
        else:
            for j in range(3, 5):
                if self.label_msg[j].cget("text"):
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
            self.ftypes = [
                (
                    self._("All image files"),
                    tuple(x + y for x, y in zip(("*", "*"), tuple(self.valid_files))),
                ),
            ]
            # Enable tab for original image, disabled by a session with text
            self.tabControl[0].tab(0, state="normal")
        else:
            self.valid_files = [".txt"]
            self.ftypes = [(self._("Text files"), "*.txt")]
            # Disable tab for original image
            self.tabControl[0].tab(0, state="disabled")

        self.m_stereo = self.mode_stereo.get()

        self.popup.destroy()

        self.btn_start.config(state="disabled", relief="raised")  # disable add session button
        self.btn_add_folder.config(state="normal")  # enable adding images per folder
        self.btn_zoom_more.config(state="disabled")  # disable zoom in button
        self.btn_zoom_less.config(state="disabled")  # disable zoom out button
        self.btn_locate.config(state="disabled")  # disable locate button
        self.btn_play.config(state="disabled")  # disable run calibration button
        self.btn_delete.config(state="normal")  # enable delete session button
        self.btn_settings.config(state="normal")  # enable settings button
        self.btn_target.config(state="normal")  # enable show target button
        self.btn_export.config(state="disabled")  # disable export button
        self.btn_export2.config(state="disabled")  # disable export button

        if self.m_stereo:
            self.n_cameras = 2
            # disable adding images per file button
            self.btn_add_file.config(state="disabled")
            # set GUI for two camera
            self.show_second_camera(True)
            # Enable tab for extrinsic Reprojection
            self.tabControl[0].tab(len(self.list_panel[0]) - 1, state="normal")
        else:
            self.n_cameras = 1
            # set GUI for one camera
            self.show_second_camera(False)
            self.btn_add_file.config(state="normal")  # enable adding per file
            # Disable tab for extrinsic Reprojection
            self.tabControl[0].tab(len(self.list_panel[0]) - 1, state="disabled")

    def traces_GUI(self):
        """Function to trace all the changes in tkinter variables."""
        # link changes in number of poses for updating function
        self.n_total.trace_add("write", self.update_added_deleted)
        # link changes in width and height to plotting function
        self.pattern_type.trace_id = self.pattern_type.trace_add("write", self.pattern_default)
        self.image_width.trace_id = self.image_width.trace_add("write", self.check_errors_and_plot)
        self.image_height.trace_id = self.image_height.trace_add(
            "write", self.check_errors_and_plot
        )
        self.pattern_width.trace_id = self.pattern_width.trace_add(
            "write", self.check_errors_and_plot
        )
        self.pattern_height.trace_id = self.pattern_height.trace_add(
            "write", self.check_errors_and_plot
        )
        self.feature_distance.trace_id = self.feature_distance.trace_add(
            "write", self.check_errors_and_plot
        )
        # link changes in selected pose to update GUI
        self.index.trace_add("write", self.update_index_corner)
        # camera parameters
        self.fx[0].trace_add("write", self.updatePicture)
        # link changes when selecting index
        self.select_feature.bind("<<ComboboxSelected>>", self.update_index_corner)

    def initUI(self, *args, **kwargs):
        """Function to create the main window.

        Creates toolbar, data browser, panel of tabs of images, error charts
        and calculated parameters visualization.
        """
        # frames definition and positioning ##
        self.frm = []
        for i in range(7):
            self.frm.append(tk.Frame(self.master))
            self.frm[-1].rowconfigure(0, weight=1)
            self.frm[-1].columnconfigure(0, weight=1)
            # self.frm[-1].propagate(0)
        # frame for toolbar
        self.frm[0].grid(row=0, column=0, columnspan=6, sticky=tk.W)
        # frame for Listbox
        self.frm[1].grid(row=1, column=0, rowspan=3, sticky="nswe")
        # set frame width 10% of screen width
        self.frm[1].configure(width=self.screen_width * 0.1)

        # frame for pictures first camera
        self.frm[2].grid(row=1, column=1, sticky="nswe")
        # set frame width 28% of screen width
        self.frm[2].configure(
            width=self.screen_width * 0.28 * 0.9, height=(self.screen_height - 25) / 2
        )

        # frame for intrinsics first camera
        self.frm[3].grid(row=1, column=2, sticky=tk.N + tk.S)
        # set frame width 15% of screen width
        self.frm[3].configure(
            width=self.screen_width * 0.15 * 0.9, height=(self.screen_height - 25) / 2
        )

        # frame for extrinsics
        self.frm[4].grid(row=1, column=3, sticky=tk.N + tk.S)
        # set frame width 14% of screen width
        self.frm[4].configure(
            width=self.screen_width * 0.14 * 0.9, height=(self.screen_height - 25) / 2
        )

        # frame for intrinsics second camera
        self.frm[5].grid(row=1, column=4, sticky=tk.N + tk.S)
        # set frame width 15% of screen width
        self.frm[5].configure(
            width=self.screen_width * 0.15 * 0.9, height=(self.screen_height - 25) / 2
        )

        # frame for pictures second camera
        self.frm[6].grid(row=1, column=5, sticky="nswe")
        # set frame width 28% of screen width
        self.frm[6].configure(
            width=self.screen_width * 0.28 * 0.9, height=(self.screen_height - 25) / 2
        )

        # keep the rows of the parameters together in a larger window
        for i in (3, 4, 5):
            self.frm[i].rowconfigure(0, weight=0)

        self.frm_charts = tk.Frame(self.master)
        self.frm_charts.grid(row=2, column=1, columnspan=5, sticky="nswe")
        for i in range(4):
            self.frm.append(tk.Frame(self.frm_charts))
            self.frm[-1].rowconfigure(0, weight=1)
            self.frm[-1].columnconfigure(0, weight=1)
            # self.frm[-1].propagate(0)

        # frame for first grafic first camera
        self.frm[7].grid(row=0, column=0, sticky="nswe")
        # frame for first grafic second camera
        self.frm[8].grid(row=0, column=1, sticky="nswe")
        # frame for second grafic first camera
        self.frm[9].grid(row=1, column=0, sticky="nswe")
        # frame for second grafic second camera
        self.frm[10].grid(row=1, column=1, sticky="nswe")

        self.add_hint(
            self.frm[1],
            self._(
                "The data browser shows all images used for calibration. To see an "
                "image on the right, click on its name in the list."
            ),
        )
        self.add_hint(
            self.frm[3],
            self._("Mean results and the standard deviation of the first cameras intrinsics."),
        )
        self.add_hint(
            self.frm[4], self._("Mean results and the standard deviation of the stereo extrinsics.")
        )
        self.add_hint(
            self.frm[5],
            self._("Mean results and the standard deviation of the second cameras intrinsics."),
        )
        self.add_hint(
            self.frm[7],
            self._(
                "RMS Diagramm over all images of the first camera. To view an image, "
                "select its error block."
            ),
        )
        self.add_hint(
            self.frm[8],
            self._(
                "RMS Diagramm over all images of the second camera. To view an image, "
                "select its error block."
            ),
        )
        self.add_hint(
            self.frm[9],
            self._(
                "Pixel distance error of the above selected image over all of its "
                "features. By selecting an error block, the feature is higlighted in "
                "the intrinsic and extrinsic tab."
            ),
        )
        self.add_hint(
            self.frm[10],
            self._(
                "Pixel distance error of the above selected image over all of its "
                "features. By selecting an error block, the feature is higlighted in "
                "the intrinsic and extrinsic tab."
            ),
        )

        # loading icons for toolbar #
        # defining icons path
        path_open = os.path.join(ICONS, "open.png")
        path_zoommore = os.path.join(ICONS, "zoommore.png")
        path_zoomless = os.path.join(ICONS, "zoomless.png")
        path_play = os.path.join(ICONS, "play.png")
        path_folder = os.path.join(ICONS, "folder.png")
        path_delete = os.path.join(ICONS, "delete.png")
        path_plus = os.path.join(ICONS, "plus.png")
        path_export = os.path.join(ICONS, "export.png")
        path_settings = os.path.join(ICONS, "settings.png")
        path_target = os.path.join(ICONS, "target.png")
        path_export2 = os.path.join(ICONS, "exportall.png")
        path_locate = os.path.join(ICONS, "locate.png")
        path_move_feature = os.path.join(ICONS, "movefeature.png")
        # loading tk object for the icons
        self.icono_open = self.load_icon(path_open)
        self.icono_zoommore = self.load_icon(path_zoommore)
        self.icono_zoomless = self.load_icon(path_zoomless)
        self.icono_play = self.load_icon(path_play)
        self.icono_folder = self.load_icon(path_folder)
        self.icono_delete = self.load_icon(path_delete)
        self.icono_plus = self.load_icon(path_plus)
        self.icono_export = self.load_icon(path_export)
        self.icono_settings = self.load_icon(path_settings)
        self.icono_target = self.load_icon(path_target)
        self.icono_export2 = self.load_icon(path_export2)
        self.icono_locate = self.load_icon(path_locate)
        self.icono_move_feature = self.load_icon(path_move_feature)

        # toolbar configuration #
        # icons assignment and trace of functions to the buttons
        self.btn_start = tk.Button(
            self.frm[0], image=self.icono_plus, command=self.add_session_popup
        )
        self.btn_add_file = tk.Button(
            self.frm[0],
            state=tk.DISABLED,
            image=self.icono_open,
            command=lambda: self.add_file("p"),
        )
        self.btn_add_folder = tk.Button(
            self.frm[0],
            state=tk.DISABLED,
            image=self.icono_folder,
            command=lambda: self.add_file("f"),
        )
        self.btn_zoom_more = tk.Button(self.frm[0], state=tk.DISABLED, image=self.icono_zoommore)
        self.btn_zoom_less = tk.Button(self.frm[0], state=tk.DISABLED, image=self.icono_zoomless)
        self.btn_zoom_more.config(
            command=lambda: self.toggle_zoom_buttons(self.btn_zoom_more, self.btn_zoom_less)
        )
        self.btn_zoom_less.config(
            command=lambda: self.toggle_zoom_buttons(self.btn_zoom_less, self.btn_zoom_more)
        )
        self.btn_move_feature = tk.Button(
            self.frm[0], state=tk.DISABLED, image=self.icono_move_feature, command=self.move_feature
        )
        self.select_feature = ttk.Combobox(
            self.frm[0],
            state="readonly",
            textvariable=self.index_corner,
            values=["-1", "-2", "-3", "-4"],
            width=3,
        )
        self.btn_change_feature = tk.Button(
            self.frm[0], text=self._("Change"), command=self.popupmsg_changes
        )
        self.btn_locate = tk.Button(
            self.frm[0],
            state=tk.DISABLED,
            image=self.icono_locate,
            command=self.clickpoint_to_image,
        )
        self.btn_play = tk.Button(
            self.frm[0], state=tk.DISABLED, image=self.icono_play, command=self.play_popup
        )
        self.btn_delete = tk.Button(
            self.frm[0], state=tk.DISABLED, image=self.icono_delete, command=self.popupmsg_deleting
        )
        self.btn_settings = tk.Button(
            self.frm[0],
            state=tk.DISABLED,
            image=self.icono_settings,
            command=self.popup_configuration,
        )
        self.btn_target = tk.Button(
            self.frm[0], state=tk.DISABLED, image=self.icono_target, command=self.target_popup
        )
        self.btn_export = tk.Button(
            self.frm[0],
            state=tk.DISABLED,
            image=self.icono_export,
            command=self.exportCalibrationParameters,
        )
        self.btn_export2 = tk.Button(
            self.frm[0],
            state=tk.DISABLED,
            image=self.icono_export2,
            command=self.exportCalibrationParametersIteration,
        )

        # Binding the hint boxes to the buttons
        self.add_hint(self.btn_start, self._("Start a new session."))
        self.add_hint(self.btn_add_file, self._("Adding single image files."))
        self.add_hint(self.btn_add_folder, self._("Adding image files of a folder."))
        self.add_hint(self.btn_zoom_more, self._("Activate zoom-in function for images."))
        self.add_hint(self.btn_zoom_less, self._("Activate zoom-out function for images."))
        self.add_hint(
            self.btn_move_feature, self._("Activate moving a feature of the selected image.")
        )
        self.add_hint(
            self.select_feature,
            self._("Number of the feature to move. Click on its new position in the image."),
        )
        self.add_hint(self.btn_change_feature, self._("Apply the new position of the feature."))
        self.add_hint(self.btn_locate, self._("Activate locating image by click"))
        self.add_hint(self.btn_play, self._("Start a calibration run."))
        self.add_hint(self.btn_delete, self._("Delete the active session."))
        self.add_hint(self.btn_settings, self._("Set different calibration flags."))
        self.add_hint(self.btn_target, self._("Show the configured target."))
        self.add_hint(self.btn_export, self._("Export the mean parameters."))
        self.add_hint(self.btn_export2, self._("Export the parameters of every subsample."))

        # TODO: Write text for each infobox!

        # buttons positioning
        self.btn_start.grid(row=0, column=0, sticky=tk.W)
        self.btn_add_file.grid(row=0, column=1, sticky=tk.W)
        self.btn_add_folder.grid(row=0, column=2, sticky=tk.W)
        self.btn_zoom_more.grid(row=0, column=3, sticky=tk.W)
        self.btn_zoom_less.grid(row=0, column=4, sticky=tk.W)
        self.btn_move_feature.grid(row=0, column=5, sticky=tk.W)
        self.btn_locate.grid(row=0, column=8, sticky=tk.W)
        self.btn_play.grid(row=0, column=9, sticky=tk.W)
        self.btn_delete.grid(row=0, column=10, sticky=tk.W)
        self.btn_settings.grid(row=0, column=11, sticky=tk.W)
        self.btn_target.grid(row=0, column=12, sticky=tk.W)
        self.btn_export.grid(row=0, column=13, sticky=tk.W)
        self.btn_export2.grid(row=0, column=14, sticky=tk.W)

        # scrollbar and listbox initialization #
        tk.Label(self.frm[1], text=self._("Data Browser")).pack()
        sb = tk.Scrollbar(self.frm[1], orient="vertical")
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox = tk.Listbox(self.frm[1], yscrollcommand=sb.set, selectmode=tk.EXTENDED)
        self.listbox.pack(expand=True, fill=tk.Y)
        self.listbox.bind("<Button-1>", self.on_listbox_click)
        self.listbox.bind("<<ListboxSelect>>", self.updateSelection)
        sb.config(command=self.listbox.yview)

        # variables initialization for tabs of images and camera #
        # parameters visualization #
        # tab control for initialization and positioning
        self.tabControl = []
        # list of panels for visualization -
        # - list of panels shape is [camera][images] - -
        # - - where posibles values are for camera: 0 or 1, and for
        # images 0,1,2,3 (original, feature,cloud map, intrinisc, extrinsic)
        self.list_panel = []
        self.list_image_on_panel = []
        self.c_labels = [[], [], []]
        tab_names = [
            self._("Original"),
            self._("Features"),
            self._("Cloud Map"),
            self._("Intrinsic"),
            self._("Extrinsic"),
        ]

        # panel for pictures definition
        for j in range(2):
            sub_frame = self.frm[2 + 4 * j]
            self.list_panel.append([])
            self.list_image_on_panel.append([])
            self.tabControl.append(ttk.Notebook(sub_frame))
            # initialization and positioning of
            # labels for visualization of intrinsics
            sub_frame = self.frm[3 + 2 * j]
            for p in range(15):
                for q in range(3):
                    if p == 0 or p == 6 or p == 13:
                        if q == 0:
                            self.c_labels[j].append(tk.Label(sub_frame, font=("", 8)))
                            self.c_labels[j][-1].grid(
                                row=p, column=1, columnspan=3, sticky=tk.N + tk.S
                            )
                    elif p == 14:
                        if q == 0:
                            self.c_labels[j].append(tk.Label(sub_frame, font=("", 8)))
                            self.c_labels[j][-1].grid(row=p, column=1 + q, sticky=tk.N + tk.S)
                        elif q == 1:
                            self.c_labels[j].append(tk.Label(sub_frame, font=("", 8)))
                            self.c_labels[j][-1].grid(
                                row=p, column=1 + q, columnspan=3, sticky=tk.N + tk.S
                            )
                    else:
                        self.c_labels[j].append(tk.Label(sub_frame, font=("", 8)))
                        self.c_labels[j][-1].grid(row=p + 0, column=1 + q, sticky=tk.N + tk.S)
            # positioning of images in panels and trace of click event for zoom
            for i in range(5):
                tab = ttk.Frame(self.tabControl[j])
                self.tabControl[j].add(tab, text=tab_names[i])
                tab.rowconfigure(0, weight=1)
                tab.columnconfigure(0, weight=1)
                width, height = self.panel_size[j]
                self.list_panel[j].append(
                    tk.Canvas(tab, width=width, height=height, highlightthickness=0)
                )
                self.list_panel[j][i].grid(row=0, column=0, sticky="nswe")
                self.list_panel[j][i].bind("<Configure>", lambda e, a=j: self.resize_panel(e, a))
                self.list_panel[j][i].bind("<Button-1>", lambda e, a=j: self.click_to_zoom(e, a))
                self.list_panel[j][i].bind("<Button-4>", lambda e: self.scroll_to_zoom("m", e))
                self.list_panel[j][i].bind("<Button-5>", lambda e: self.scroll_to_zoom("l", e))
                self.list_image_on_panel[j].append(
                    self.list_panel[j][i].create_image(0, 0, anchor=tk.N + tk.W, image=None)
                )
            self.tabControl[j].grid(row=0, column=0, sticky="nswe")

            self.add_hint(self.list_panel[j][0], self._("The original image is shown here."))
            self.add_hint(
                self.list_panel[j][1], self._("The detected calibration target is shown here.")
            )
            self.add_hint(
                self.list_panel[j][2],
                self._(
                    "The distribution of the features over all images are shown here. Dark "
                    "blue areas mean that the target was never in this image region."
                ),
            )
            self.add_hint(
                self.list_panel[j][3],
                self._(
                    "The detected calibration target is shown here. After the calibration, "
                    "the target reprojection is drawn in additionally."
                ),
            )
            self.add_hint(
                self.list_panel[j][4],
                self._(
                    "The detected calibration target is shown here. After the calibration, "
                    "the target reprojection from the view of the other camera is drawn in "
                    "additionally."
                ),
            )

        # definition of text of labels
        for j in range(2):
            self.c_labels[j][0].config(text=self._("CAMERA MATRIX"))
            self.c_labels[j][2].config(text="\u03bc")
            self.c_labels[j][3].config(text="SD")
            self.c_labels[j][4].config(text="fx")
            self.c_labels[j][5].config(textvariable=self.fx[j])
            self.c_labels[j][6].config(textvariable=self.sd_fx[j], fg="#9a1046")
            self.c_labels[j][7].config(text="fy")
            self.c_labels[j][8].config(textvariable=self.fy[j])
            self.c_labels[j][9].config(textvariable=self.sd_fy[j], fg="#9a1046")
            self.c_labels[j][10].config(text="cx")
            self.c_labels[j][11].config(textvariable=self.cx[j])
            self.c_labels[j][12].config(textvariable=self.sd_cx[j], fg="#9a1046")
            self.c_labels[j][13].config(text="cy")
            self.c_labels[j][14].config(textvariable=self.cy[j])
            self.c_labels[j][15].config(textvariable=self.sd_cy[j], fg="#9a1046")
            self.c_labels[j][16].config(text=self._("DISTORTION COEFFICIENTS"))
            self.c_labels[j][18].config(text="\u03bc")
            self.c_labels[j][19].config(text="SD")
            self.c_labels[j][20].config(text="k1")
            self.c_labels[j][21].config(textvariable=self.k1[j])
            self.c_labels[j][22].config(textvariable=self.sd_k1[j], fg="#9a1046")
            self.c_labels[j][23].config(text="k2")
            self.c_labels[j][24].config(textvariable=self.k2[j])
            self.c_labels[j][25].config(textvariable=self.sd_k2[j], fg="#9a1046")
            self.c_labels[j][26].config(text="k3 (p1)")
            self.c_labels[j][27].config(textvariable=self.k3[j])
            self.c_labels[j][28].config(textvariable=self.sd_k3[j], fg="#9a1046")
            self.c_labels[j][29].config(text="k4 (p2)")
            self.c_labels[j][30].config(textvariable=self.k4[j])
            self.c_labels[j][31].config(textvariable=self.sd_k4[j], fg="#9a1046")
            self.c_labels[j][32].config(text="k5 (k3)")
            self.c_labels[j][33].config(textvariable=self.k5[j])
            self.c_labels[j][34].config(textvariable=self.sd_k5[j], fg="#9a1046")
            self.c_labels[j][35].config(text=self._("REPROJECTION ERROR"))
            self.c_labels[j][36].config(text="RMS")
            self.c_labels[j][37].config(textvariable=self.rms_tk[j])

        # subframe definition and positioning
        sub_frame = self.frm[4]

        # initialization and positioning of
        # labels for visualization of extrinsics
        self.c_labels[2].append(tk.Label(sub_frame, font=("", 8)))
        self.c_labels[2][-1].grid(row=1, column=1, columnspan=3, sticky=tk.N + tk.S)
        for m in range(3):
            for q in range(3):
                self.c_labels[2].append(tk.Label(sub_frame, font=("", 8)))
                self.c_labels[2][-1].grid(row=m + 2, column=1 + q, sticky=tk.N + tk.S)
        self.c_labels[2].append(tk.Label(sub_frame, font=("", 8)))
        self.c_labels[2][-1].grid(row=11, column=1, columnspan=3, sticky=tk.N + tk.S)
        for m in range(3):
            self.c_labels[2].append(tk.Label(sub_frame, font=("", 8)))
            self.c_labels[2][-1].grid(row=m + 12, column=1, columnspan=3, sticky=tk.N + tk.S)
        self.c_labels[2].append(tk.Label(sub_frame, font=("", 8)))
        self.c_labels[2][-1].grid(row=15, column=1, columnspan=3, sticky=tk.N + tk.S)
        self.c_labels[2].append(tk.Label(sub_frame, font=("", 8)))
        self.c_labels[2][-1].grid(row=16, column=1, columnspan=3, sticky=tk.N + tk.S)
        # definition of text of labels
        self.c_labels[2][0].config(text=self._("ROTATION MATRIX"))
        self.c_labels[2][10].config(text=self._("TRANSLATIONAL VECTOR"))
        self.c_labels[2][14].config(text=self._("REPROJECTION ERROR"))
        for j in range(3):
            self.c_labels[2][11 + j].config(textvariable=self.T_tk[j])
            for i in range(3):
                self.c_labels[2][1 + i + j * 3].config(textvariable=self.R_tk[j][i])
        self.c_labels[2][15].config(textvariable=self.rms_tk[2])

        # definition of error bar charts
        # event for the bars bases on:
        # https://matplotlib.org/users/event_handling.html
        # Draggable rectangle exercise
        xlabel_names = [self._("Images"), self._("Features")]
        title_names = [self._("RMS Reprojection Error"), self._("Pixel Distance Error")]
        for i in range(2):
            for j in range(2):
                # figure and subplot declaration
                self.f[i].append(
                    Figure(
                        figsize=(
                            self.screen_width / int(self.master.winfo_fpixels("1i")) * 0.45,
                            (self.screen_height - 25) / int(self.master.winfo_fpixels("1i")) * 0.25,
                        ),
                        dpi=int(self.master.winfo_fpixels("1i")),
                    )
                )
                self.ax[i].append(self.f[i][-1].add_subplot(111))
                # bar chart initialization and definition #
                # adding rectanbles to subplot
                ind = np.arange(5)
                self.ax[i][-1].bar(ind, [1] * len(ind))
                # defining object to handle plot
                # (necessary for connecting the event)
                self.bar[i].append(FigureCanvas(self.f[i][-1], master=self.frm[7 + j + 2 * i]))
                self.bar[i][-1].draw()
                self.bar[i][-1].get_tk_widget().grid(row=0, column=0, sticky="nswe")
                # adjust the borders when the window is resized
                self.f[i][-1].canvas.mpl_connect(
                    "resize_event", lambda e: e.canvas.figure.tight_layout()
                )
                # creating click event over the figures
                self.f[i][-1].canvas.mpl_connect(
                    "button_press_event", lambda e, a=i, b=j: self.on_press(e, a, b)
                )

                # clear plot for first loop
                self.ax[i][-1].clear()
                self.ax[i][-1].set_title(title_names[i], fontsize=10)
                self.ax[i][-1].set_xlabel(xlabel_names[i], fontsize=7)
                self.ax[i][-1].set_ylabel(self._("Pixels"), fontsize=7)
                self.f[i][-1].tight_layout()  # Adjust size

        # set GUI for one camera
        self.show_second_camera(False)
        # Binding keyboard events with toolbar functions
        self.master.bind("<Delete>", lambda e: self.del_single())
        self.master.bind("<Alt-F4>", self.master.quit)
        self.master.bind("<F5>", lambda event: self.btn_play.invoke())
        self.master.bind(
            "<Control-f>", lambda e: self.export_features()
        )  # functionality not in toolbar

    def show_second_camera(self, visible):
        """Function to adjust the main window to one or two cameras."""
        # extrinsics, intrinsics, pictures and graphics of the second camera
        for i in (4, 5, 6, 8, 10):
            if visible:
                self.frm[i].grid()
            else:
                self.frm[i].grid_remove()
        self.update_layout()

    def update_layout(self):
        """Function to distribute the space of the window and to set its minimum size."""
        visible = bool(self.frm[6].winfo_manager())
        n_cameras = 2 if visible else 1
        # only pictures and graphics use the space of a larger window
        self.master.update_idletasks()
        min_width = round(DEFAULT_WIDTH * self.scaling / 2)
        min_chart_height = round(MIN_CHART_HEIGHT * self.scaling)
        parameters = [self.frm[i] for i in ((3, 4, 5) if visible else (3,))]
        min_height = max(f.winfo_reqheight() for f in parameters)
        self.master.rowconfigure(1, weight=2, minsize=min_height)
        self.master.rowconfigure(2, weight=1, minsize=2 * min_chart_height)
        self.master.columnconfigure(1, weight=1, minsize=min_width)
        self.master.columnconfigure(5, weight=n_cameras - 1, minsize=min_width * (n_cameras - 1))
        for i in range(2):
            self.frm_charts.rowconfigure(i, weight=1, uniform="charts")
            # the same width for both cameras
            self.frm_charts.columnconfigure(
                i, weight=int(i < n_cameras), uniform="charts" if visible else ""
            )
        self.master.minsize(
            self.frm[1].winfo_reqwidth()
            + sum(f.winfo_reqwidth() for f in parameters)
            + n_cameras * min_width,
            self.frm[0].winfo_reqheight() + min_height + 2 * min_chart_height,
        )

    def add_hint(self, widget, message):
        """Function to show a hint while the mouse is over the widget."""
        widget.bind("<Enter>", lambda event: self.entry_mouse_enter(event, message))
        widget.bind("<Leave>", self.entry_mouse_leave)

    def entry_mouse_enter(self, event, message="I got no message!"):
        """Mouseover event loading hint."""
        # back from a widget inside of the same frame, keep the hint
        if self.my_hint_label is not None and self.my_hint_label.message == message:
            return
        self.entry_mouse_leave(None)
        self.my_hint_label = hl.MyHintLabel(message)

    def entry_mouse_leave(self, event):
        """Mouseleave event destroying hint."""
        # a frame is also left when the mouse enters a widget inside of it
        if event is not None:
            inside = str(self.master.tk.call("winfo", "containing", event.x_root, event.y_root))
            if inside.startswith(str(event.widget) + "."):
                return
        if self.my_hint_label is not None:
            self.my_hint_label.destroy()
            self.my_hint_label = None
