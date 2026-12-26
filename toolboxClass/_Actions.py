import logging
import os

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QDesktopServices,
    QIcon,
    QKeySequence,
    QPainter,
    QPixmap,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolBar, QWidget

from toolboxClass.miscTools.settings import load_theme, save_theme
from toolboxClass.miscTools.theme import apply_theme, text_color
from toolboxClass.miscTools.widgets import VariableComboBox, push_button

logging.basicConfig(level=logging.ERROR)

# independent of the folder in which the toolbox is started
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICONS = os.path.join(ROOT, "icons")
# index of the tab which needs two cameras
EXTRINSIC_VIEW = 4
# visibility of the icons of disabled actions, between 0 and 255
DISABLED_ALPHA = 110
MANUAL = os.path.join(ROOT, "docs", "UserManual.pdf")


class Mixin:
    """Menus, toolbar and status bar, the menus and the toolbar use the same actions."""

    def load_icon(self, name, color):
        """Function to load an icon in the size of the scaled GUI with the given color."""
        ratio = self.master.devicePixelRatioF()
        pixmap = QPixmap(os.path.join(ICONS, name + ".png"))
        pixmap = pixmap.scaled(
            pixmap.size() * self.scaling * ratio,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        # the files are black, which is invisible in a dark theme
        painter = QPainter(pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(pixmap.rect(), color)
        painter.end()
        pixmap.setDevicePixelRatio(ratio)
        return pixmap

    def update_icons(self):
        """Function to draw the icons with the colors of the theme."""
        color = text_color()
        disabled = QColor(color)
        disabled.setAlpha(DISABLED_ALPHA)
        for action, name in self.icons.items():
            icon = QIcon(self.load_icon(name, color))
            # some styles draw disabled icons nearly invisible
            icon.addPixmap(self.load_icon(name, disabled), QIcon.Mode.Disabled)
            action.setIcon(icon)

    def update_theme(self):
        """Function to use the colors of the theme where Qt does not do it."""
        self.update_icons()
        self.frm_intrinsics.update_colors()
        self.frm_extrinsics.update_colors()
        self.update_chart_colors()
        self.update_scene()

    def select_theme(self, theme):
        """Function to change the theme immediately and for the next start."""
        save_theme(theme)
        apply_theme(theme)

    def create_action(
        self,
        text,
        command,
        hint,
        icon=None,
        short_text=None,
        shortcuts=(),
        checkable=False,
        role=QAction.MenuRole.NoRole,
    ):
        """Function to create an action for the menus and the toolbar.

        Args:
            text: Text in the menu.
            command: Function called without arguments.
            hint: Text of the tooltip and the status bar.
            icon: Name of the icon.
            short_text: Text in the toolbar.
            shortcuts: Names of the keys, the menu shows the first one.
            checkable: Whether it can be switched on and off.
            role: Position in the menu of macOS.
        """
        action = QAction(text, self.master)
        action.setMenuRole(role)
        if icon:
            self.icons[action] = icon
        if short_text:
            action.setIconText(short_text)
        action.setShortcuts([QKeySequence(s) for s in shortcuts])
        action.setCheckable(checkable)
        action.setStatusTip(hint)
        if shortcuts:
            hint += " (%s)" % action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        action.setToolTip(hint)
        action.triggered.connect(lambda: command())
        return action

    def create_actions(self):
        """Function to create all actions, update_actions() enables them."""
        # names of the icons
        self.icons = {}
        # file
        self.act_new = self.create_action(
            self._("New Session..."),
            self.new_session,
            self._("Start a new session."),
            icon="plus",
            short_text=self._("New"),
            shortcuts=["Ctrl+N"],
        )
        self.act_add_file = self.create_action(
            self._("Add Images..."),
            lambda: self.add_file("p"),
            self._("Adding single image files."),
            icon="open",
            short_text=self._("Images"),
            shortcuts=["Ctrl+O"],
        )
        self.act_add_folder = self.create_action(
            self._("Add Folder..."),
            lambda: self.add_file("f"),
            self._("Adding image files of a folder."),
            icon="folder",
            short_text=self._("Folder"),
            shortcuts=["Ctrl+Shift+O"],
        )
        self.act_export = self.create_action(
            self._("Mean Parameters..."),
            self.exportCalibrationParameters,
            self._("Export the mean parameters."),
            shortcuts=["Ctrl+E"],
        )
        self.act_export_all = self.create_action(
            self._("Parameters of Every Subsample..."),
            self.exportCalibrationParametersIteration,
            self._("Export the parameters of every subsample."),
            icon="exportall",
        )
        self.act_export_report = self.create_action(
            self._("Calibration Report..."),
            self.export_report,
            self._("Export a report with all results and charts as PDF."),
            icon="export",
            short_text=self._("Export"),
            shortcuts=["Ctrl+R"],
        )
        self.act_export_features = self.create_action(
            self._("Features..."),
            self.export_features,
            self._("Export the features of the target and the images."),
            shortcuts=["Ctrl+F"],
        )
        self.act_close = self.create_action(
            self._("Close Session"),
            self.close_session,
            self._("Close the active session."),
            icon="delete",
            shortcuts=["Ctrl+W"],
        )
        self.act_settings = self.create_action(
            self._("Settings..."),
            self.settings_popup,
            self._("Set the language and the size of the program."),
            shortcuts=["Ctrl+,"],
            role=QAction.MenuRole.PreferencesRole,
        )
        group = QActionGroup(self.master)
        self.act_themes = {}
        for theme, text, hint in (
            ("system", self._("System"), self._("Use the colors of the system.")),
            ("light", self._("Light"), self._("Use a light background.")),
            ("dark", self._("Dark"), self._("Use a dark background.")),
        ):
            action = self.create_action(
                text, lambda theme=theme: self.select_theme(theme), hint, checkable=True
            )
            group.addAction(action)
            self.act_themes[theme] = action
        self.act_themes[load_theme()].setChecked(True)
        self.act_quit = self.create_action(
            self._("Quit"),
            self.master.close,
            self._("Quit the program."),
            shortcuts=["Ctrl+Q", "Alt+F4"],
            role=QAction.MenuRole.QuitRole,
        )
        # edit
        self.act_move_feature = self.create_action(
            self._("Move Feature"),
            lambda: self.select_tool(self.act_move_feature),
            self._("Activate moving a feature of the selected image."),
            icon="movefeature",
            checkable=True,
        )
        self.act_change_feature = self.create_action(
            self._("Apply New Position..."),
            self.popupmsg_changes,
            self._("Apply the new position of the feature."),
        )
        self.act_remove = self.create_action(
            self._("Remove Selected Images"),
            self.del_single,
            self._("Remove the images selected in the data browser from the session."),
            shortcuts=["Del"],
        )
        # view
        self.act_zoom_more = self.create_action(
            self._("Zoom In by Click"),
            lambda: self.select_tool(self.act_zoom_more),
            self._("Activate zoom-in function for images."),
            icon="zoommore",
            short_text=self._("Zoom In"),
            checkable=True,
        )
        self.act_zoom_less = self.create_action(
            self._("Zoom Out by Click"),
            lambda: self.select_tool(self.act_zoom_less),
            self._("Activate zoom-out function for images."),
            icon="zoomless",
            short_text=self._("Zoom Out"),
            checkable=True,
        )
        self.act_zoom_reset = self.create_action(
            self._("Reset Zoom"),
            self.reset_zoom,
            self._("Show the complete images."),
            shortcuts=["Ctrl+0"],
        )
        self.act_locate = self.create_action(
            self._("Locate Image by Click"),
            lambda: self.select_tool(self.act_locate),
            self._("Activate locating image by click"),
            icon="locate",
            short_text=self._("Locate"),
            checkable=True,
        )
        self.act_target = self.create_action(
            self._("Show Target..."),
            self.target_popup,
            self._("Show the configured target."),
            icon="target",
        )
        self.create_view_actions()
        # calibration
        self.act_run = self.create_action(
            self._("Run..."),
            self.play_popup,
            self._("Start a calibration run."),
            icon="play",
            short_text=self._("Calibrate"),
            shortcuts=["F5"],
        )
        self.act_options = self.create_action(
            self._("Options..."),
            self.popup_configuration,
            self._("Set different calibration flags."),
            icon="settings",
        )
        # help
        self.act_manual = self.create_action(
            self._("User Manual"),
            self.open_manual,
            self._("Open the user manual."),
            shortcuts=["F1"],
        )
        self.act_about = self.create_action(
            self._("About"),
            self.about_popup,
            self._("Show the versions of the program."),
            role=QAction.MenuRole.AboutRole,
        )
        # only one of them can be active
        self.tools = [
            self.act_zoom_more,
            self.act_zoom_less,
            self.act_move_feature,
            self.act_locate,
        ]
        self.update_icons()

    def create_view_actions(self):
        """Function to create the actions to select a tab and to show or hide an area."""
        self.views = [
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
            (
                self._("3D View"),
                self._(
                    "The cameras, their fields of view and the targets are shown in space. "
                    "Rotate it with the mouse, zoom with the mouse wheel."
                ),
            ),
        ]
        group = QActionGroup(self.master)
        self.act_views = []
        for i, (name, hint) in enumerate(self.views):
            action = self.create_action(
                name,
                lambda i=i: self.tabs.setCurrentIndex(i),
                hint,
                shortcuts=["Ctrl+%d" % (i + 1)],
                checkable=True,
            )
            group.addAction(action)
            self.act_views.append(action)
        self.act_views[0].setChecked(True)

        self.act_show_browser = self.create_action(
            self._("Show Data Browser"),
            lambda: self.frm_browser.setVisible(self.act_show_browser.isChecked()),
            self._("Show or hide the list of the images."),
            checkable=True,
        )
        self.act_show_results = self.create_action(
            self._("Show Results"),
            lambda: self.frm_results.setVisible(self.act_show_results.isChecked()),
            self._("Show or hide the calculated parameters."),
            checkable=True,
        )
        self.act_show_charts = self.create_action(
            self._("Show Error Charts"),
            lambda: self.frm_charts.setVisible(self.act_show_charts.isChecked()),
            self._("Show or hide the charts of the reprojection errors."),
            checkable=True,
        )
        for action in (self.act_show_browser, self.act_show_results, self.act_show_charts):
            action.setChecked(True)

    def create_menus(self):
        """Function to create the menu bar, None is a separator."""
        self.menus = []
        for title, actions in (
            (
                self._("&File"),
                [
                    self.act_new,
                    self.act_add_file,
                    self.act_add_folder,
                    None,
                    (
                        self._("Export"),
                        [
                            self.act_export_report,
                            self.act_export,
                            self.act_export_all,
                            self.act_export_features,
                        ],
                    ),
                    None,
                    self.act_close,
                    None,
                    (self._("Theme"), list(self.act_themes.values())),
                    self.act_settings,
                    None,
                    self.act_quit,
                ],
            ),
            (
                self._("&Edit"),
                [self.act_move_feature, self.act_change_feature, None, self.act_remove],
            ),
            (
                self._("&View"),
                [
                    *self.act_views,
                    None,
                    self.act_zoom_more,
                    self.act_zoom_less,
                    self.act_zoom_reset,
                    None,
                    self.act_locate,
                    self.act_target,
                    None,
                    self.act_show_browser,
                    self.act_show_results,
                    self.act_show_charts,
                ],
            ),
            (self._("&Calibration"), [self.act_run, self.act_options]),
            (self._("&Help"), [self.act_manual, self.act_about]),
        ):
            menu = self.master.menuBar().addMenu(title)
            self.menus.append(menu)
            self.fill_menu(menu, actions)

    def fill_menu(self, menu, actions):
        """Function to add actions, separators (None) and submenus (title, actions)."""
        for action in actions:
            if action is None:
                menu.addSeparator()
            elif isinstance(action, tuple):
                self.fill_menu(menu.addMenu(action[0]), action[1])
            else:
                menu.addAction(action)

    def create_toolbar(self):
        """Function to create the toolbar with the most frequent actions."""
        self.toolbar = QToolBar(self._("Toolbar"))
        self.toolbar.setMovable(False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        size = self.load_icon("plus", text_color()).deviceIndependentSize().toSize()
        self.toolbar.setIconSize(QSize(size))
        # there is no menu to show a hidden toolbar again
        self.master.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)

        # only visible while moving a feature
        frame = QWidget()
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        self.select_feature = VariableComboBox(self.index_corner)
        self.add_hint(
            self.select_feature,
            self._("Number of the feature to move. Click on its new position in the image."),
        )
        self.btn_change_feature = push_button(self._("Change"), self.act_change_feature.trigger)
        self.add_hint(self.btn_change_feature, self._("Apply the new position of the feature."))
        layout.addWidget(self.select_feature)
        layout.addWidget(self.btn_change_feature)

        for action in (self.act_new, self.act_add_file, self.act_add_folder):
            self.toolbar.addAction(action)
        self.toolbar.addSeparator()
        for action in (self.act_zoom_more, self.act_zoom_less, self.act_locate):
            self.toolbar.addAction(action)
        self.toolbar.addAction(self.act_move_feature)
        self.moving_widgets = self.toolbar.addWidget(frame)
        self.moving_widgets.setVisible(False)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.act_run)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.act_export_report)
        self.master.addToolBar(self.toolbar)

    def create_status_bar(self):
        """Function to create the status bar, it also shows the hints of the menus."""
        self.label_session = QLabel()
        self.master.statusBar().addWidget(self.label_session)

    def update_actions(self):
        """Function to enable the actions which are possible for the current session."""
        session = self.n_cameras > 0
        images = session and self.n_total.get() > 0
        if not images:
            for tool in self.tools:
                tool.setChecked(False)
            self.moving_widgets.setVisible(False)
        # the images of two cameras are only added by folders
        self.act_add_file.setEnabled(session and not self.m_stereo)
        for action in (
            self.act_add_folder,
            self.act_export_features,
            self.act_close,
            self.act_target,
            self.act_options,
        ):
            action.setEnabled(session)
        for action in (*self.tools, self.act_remove, self.act_zoom_reset, self.act_run):
            action.setEnabled(images)
        # sessions with text files have no images, one camera has no extrinsics
        views = [True] * len(self.act_views)
        if session:
            views[0] = self._("Images") in self.pattern_load.get()
            views[EXTRINSIC_VIEW] = self.m_stereo
        for i, (action, enabled) in enumerate(zip(self.act_views, views)):
            action.setEnabled(enabled)
            self.tabs.setTabEnabled(i, enabled)
        self.act_change_feature.setEnabled(self.act_move_feature.isChecked())
        self.act_export.setEnabled(self.can_export)
        self.act_export_all.setEnabled(self.can_export_all)
        # needs an image with results, all of them can be removed or replaced
        self.act_export_report.setEnabled(images and self.can_export and bool(self.r_error[0]))
        self.update_status()

    def enable_export(self, mean, all_subsamples):
        """Function to enable the export of the available results."""
        self.can_export = mean
        self.can_export_all = all_subsamples
        self.update_actions()

    def describe_target(self):
        """Function to return the type and size of the target as text."""
        if self._("Images") in self.pattern_load.get():
            return "%s %dx%d, %g mm" % (
                self.pattern_type.get(),
                self.p_width,
                self.p_height,
                self.f_distance,
            )
        return self._("%d 3D points") % len(self.object_pattern)

    def update_status(self):
        """Function to describe the active session in the status bar."""
        if self.n_cameras == 0:
            self.label_session.setText(self._("No session"))
            return
        target = self.describe_target()
        if self.m_stereo:
            texts = [self._("Stereo"), target, self._("%d image pairs") % self.n_total.get()]
            rms = self.rms[2]
        else:
            texts = [self._("One camera"), target, self._("%d images") % self.n_total.get()]
            rms = self.rms[0]
        if rms:
            text = "RMS %.3f px" % rms
            if not self.update:
                text += self._(" (Not Updated)")
            texts.append(text)
        self.label_session.setText("  \u00b7  ".join(texts))

    def new_session(self):
        """Function to start a new session, an active one has to be closed before."""
        if self.n_cameras > 0:
            self.close_session(self.add_session_popup)
        else:
            self.add_session_popup()

    def close_session(self, then=None):
        """Function to close the session, asks before images are removed.

        Args:
            then: Function called after the session was closed.
        """

        def close():
            self.del_all()
            if then is not None:
                then()

        if self.n_total.get() > 0:
            self.popupmsg_closing(close)
        else:
            close()

    def reset_zoom(self):
        """Function to show the complete images."""
        self.zoomhandler = 0
        self.updatePicture()

    def open_manual(self):
        """Function to open the manual with the default program for pdf files."""
        if not os.path.isfile(MANUAL) or not QDesktopServices.openUrl(QUrl.fromLocalFile(MANUAL)):
            self.popup_error(
                self._("User Manual"), self._("The manual can not be opened:\n%s") % MANUAL
            )
