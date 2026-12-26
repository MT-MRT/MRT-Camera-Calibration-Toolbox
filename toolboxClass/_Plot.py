import logging

import cv2
import numpy as np
from matplotlib.path import Path
from PIL import Image
from PySide6.QtGui import QImage, QPixmap

from toolboxClass.miscTools.theme import highlight_color, style_axes, text_color
from toolboxClass.partial_functions import visible_corners
from toolboxClass.plot_functions import (
    create_feature_image,
    create_heat_map,
    create_moving_features_image,
    create_projection_image,
)

logging.basicConfig(level=logging.ERROR)


class Mixin:
    def updateSelectionperclick(self, selection, i):
        """Function for the click event over the error bars."""
        # This corresponds to a click over the RMS reprojection error chart
        if i == 0:
            self.zoomhandler = 0
            self.index.set(selection - 1)
            # This make sense for update by click in bar chart
            self.listbox.select_only(selection - 1)
            self.loadBarError([1])
            self.updateBarError(0)
        # This corresponds to a click over the Pixel error chart
        else:
            self.index_corner.set(selection - 1)
            self.updatePicture(None)
            self.updateBarError(1)

    def click_to_zoom(self, x, y, camera):
        """Function for the click event with an active zoom button.

        Uses the x,y click position and calculates the image resizing scale.
        """
        self.scale = 1.0
        self.x = x
        self.y = y
        # check if the zoom in button is active and current zoom is less than
        # maximum
        if self.act_zoom_more.isChecked() and self.zoomhandler < 10:
            self.scale /= self.delta
            self.imscale /= self.delta
            self.zoomhandler += 1
        # check if the zoom out button is active and current zoom is less than
        # minimum
        elif self.act_zoom_less.isChecked() and self.zoomhandler > 0:
            self.scale *= self.delta
            self.imscale *= self.delta
            self.zoomhandler -= 1
        # check if there are loaded images and if the locate button is active
        elif self.paths[camera] and self.act_locate.isChecked():
            selection = 1
            position = self.panel_to_image(camera, self.x, self.y)
            for poly in self.polygons[camera]:
                if poly.contains_point(position):
                    self.index.set(selection - 1)
                    # This make sense for update by click in bar chart
                    self.listbox.select_only(selection - 1)
                    self.loadBarError([1])
                    self.updateBarError(0)
                    break
                selection += 1
        elif (
            self.paths[camera]
            and self.act_move_feature.isChecked()
            and self.tabs.currentIndex() == 1
        ):
            width = self.size[camera][1]
            height = self.size[camera][0]
            x_image, y_image = self.panel_to_image(camera, self.x, self.y)
            if 0 <= x_image <= width and 0 <= y_image <= height:
                self.new_coord_feature[camera] = [[x_image, y_image]]
        self.updatePicture()

    def image_size(self, camera):
        """Function to get the size (width, height) of an image without zoom.

        The image fills the panel and keeps its proportions.
        """
        height, width = self.size[camera]
        panel_width, panel_height = self.panel_size[camera]
        scale = min(panel_width / width, panel_height / height)
        return max(round(width * scale), 1), max(round(height * scale), 1)

    def visible_image(self, image, camera):
        """Function to scale the visible part of an image, all of it would be too slow.

        Returns:
            tuple: (pixmap, position), the position is the upper left corner in the panel.
        """
        # pixels of the screen for each pixel of the GUI
        ratio = self.list_panel[camera][0].devicePixelRatioF()
        start, stop, box_start, box_stop = [], [], [], []
        for offset, shown, original, panel in zip(
            self.image_offset[camera],
            self.image_size(camera),
            image.size,
            self.panel_size[camera],
        ):
            size = self.imscale * shown
            # visible pixels of the panel, at least one
            first = min(max(round(offset), 0), panel - 1)
            last = max(min(round(offset + size), panel), first + 1)
            start.append(first)
            stop.append(last)
            # the same part in the original image
            box_start.append(min(max((first - offset) / size, 0), 1) * original)
            box_stop.append(min(max((last - offset) / size, 0), 1) * original)
        if box_start[0] >= box_stop[0] or box_start[1] >= box_stop[1]:
            # zoomed to a point outside of the image
            return None, (0, 0)
        shown_size = [round((b - a) * ratio) for a, b in zip(start, stop)]
        part = image.resize(shown_size, box=(*box_start, *box_stop)).convert("RGB")
        width, height = part.size
        data = QImage(part.tobytes(), width, height, 3 * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(data)
        pixmap.setDevicePixelRatio(ratio)
        return pixmap, tuple(start)

    def panel_to_image(self, camera, x, y):
        """Function to convert a position in the panel to pixels of the original image."""
        height, width = self.size[camera]
        shown_width, shown_height = self.image_size(camera)
        x_offset, y_offset = self.image_offset[camera]
        return (
            (x - x_offset) / self.imscale * width / shown_width,
            (y - y_offset) / self.imscale * height / shown_height,
        )

    def redraw_resized(self):
        """Function to draw the images in the new size of the panels, keeps the zoom."""
        new_size = list(self.panel_size)
        for j in range(2):
            # the panels of the other tabs are not resized before they are shown
            i = self.tabs.currentIndex()
            # the 3D view has no panels
            if i >= len(self.list_panel[j]):
                break
            panel = self.list_panel[j][i]
            if panel.isVisible():
                size = panel.size()
                new_size[j] = (size.width(), size.height())
        if new_size == self.panel_size:
            return
        if self.index.get() < 0:
            self.panel_size = new_size
            return
        # keep the points in the center of the panels
        centers = [
            self.panel_to_image(j, self.panel_size[j][0] / 2, self.panel_size[j][1] / 2)
            for j in range(self.n_cameras)
        ]
        self.panel_size = new_size
        for j, (x, y) in enumerate(centers):
            height, width = self.size[j]
            shown_width, shown_height = self.image_size(j)
            self.image_offset[j] = (
                self.panel_size[j][0] / 2 - x * self.imscale * shown_width / width,
                self.panel_size[j][1] / 2 - y * self.imscale * shown_height / height,
            )
        self.updatePicture()

    def scroll_to_zoom(self, zoom_in, x, y):
        """Function to zoom with the mouse wheel at the position x, y."""
        self.scale = 1.0
        self.x = x
        self.y = y
        if zoom_in:
            if self.zoomhandler < 10:
                self.scale /= self.delta
                self.imscale /= self.delta
                self.zoomhandler += 1
        elif self.zoomhandler > 0:
            self.scale *= self.delta
            self.imscale *= self.delta
            self.zoomhandler -= 1
        self.updatePicture()

    def select_tool(self, action):
        """Function called after a tool was switched on or off, only one can be active."""
        for tool in self.tools:
            if tool is not action:
                tool.setChecked(False)
        moving = self.act_move_feature.isChecked()
        if moving:
            self.new_coord_feature = [[], []]
            self.select_feature.set_texts(range(self.p_height * self.p_width))
        self.moving_widgets.setVisible(moving)
        self.act_change_feature.setEnabled(moving)
        self.updatePicture()

    def change_position_feature(self):
        """Function to change feature position."""
        for camera in range(self.n_cameras):
            if self.new_coord_feature[camera]:
                # the results do not belong to the new position
                self.update = False
                self.detected_features[camera][self.index.get()][self.index_corner.get()] = (
                    self.new_coord_feature[camera]
                )
        self.popup.close()
        self.updatePicture()
        if self.r_error[0]:
            self.loadBarError([0, 1])
        self.update_status()

    def update_index_corner(self, *args):
        self.new_coord_feature = [[], []]
        self.updatePicture()

    def updatePicture(self, *args):
        """Function to update pictures in panel of tabs."""
        selection = self.index.get()
        # checks for a valid selection
        if selection >= 0:
            images = []
            for j in range(self.n_cameras):
                images.append([])
                # get original of the selected image
                images[j].append(Image.fromarray(self.img_original[j][selection]))
                # get images with marked features of the selected image
                if self.paths[j] and self.act_move_feature.isChecked():
                    images[j].append(Image.fromarray(self.show_moving_features(j, selection)))
                else:
                    images[j].append(Image.fromarray(self.image_features(j, selection)))
                # get heat_map for all the images in camera
                images[j].append(Image.fromarray(self.heat_map[j]))
                # get projection image with intrinsic parameters of the
                # selected image
                images[j].append(Image.fromarray(self.project_detected_features(j, selection)))
                # get projection image with the intrinsics of the other camera
                # and extrinsics between the cameras of the selected image
                images[j].append(
                    Image.fromarray(
                        self.project_detected_features(j, selection, forExtrinsics=True)
                    )
                )
            if self.zoomhandler == 0:
                self.imscale = 1
            # scale images and update panel of tabs
            for j in range(self.n_cameras):
                if self.zoomhandler != 0:
                    # keep the clicked point at its position, next to the image
                    # use its border, otherwise the image is moved out of the panel
                    offset = []
                    for start, shown, clicked in zip(
                        self.image_offset[j], self.image_size(j), (self.x, self.y)
                    ):
                        old_size = shown * self.imscale / self.scale
                        fixed = min(max(clicked, start), start + old_size)
                        offset.append(fixed + (start - fixed) * self.scale)
                    self.image_offset[j] = tuple(offset)
                else:
                    # in the center of the panel
                    width, height = self.image_size(j)
                    self.image_offset[j] = (
                        (self.panel_size[j][0] - width) // 2,
                        (self.panel_size[j][1] - height) // 2,
                    )
                for i, panel in enumerate(self.list_panel[j]):
                    self.img[j][i], position = self.visible_image(images[j][i], j)
                    panel.set_image(self.img[j][i], position)
            self.scale = 1

        # for no valid selection, update with empty picture the panel of tabs
        else:
            for panels in self.list_panel:
                for panel in panels:
                    panel.set_image(None)
        self.update_scene()

    def image_features(self, camera, index):
        """Function to create a picture with markers at the detected features."""
        features = self.detected_features[camera][index]
        im = self.img_original[camera][index]
        return create_feature_image(im, features, self.p_height, self.p_width)

    def update_added_deleted(self, *args):
        """Function to update heat map when a new image is added or an image is deleted."""
        self.polygons = [[], []]
        self.zoomhandler = 0
        if self.n_total.get() > 0:
            for j in range(self.n_cameras):
                # recalculate heat_map
                self.heat_map[j] = self.density_cloud_heat_map(j)
        for j in range(self.n_cameras):
            for i in range(len(self.paths[0])):
                # corners of the target in pixels of the original image
                corners = [
                    0,
                    self.p_height - 1,
                    self.p_width * self.p_height - 1,
                    self.p_width * self.p_height - self.p_height,
                ]
                features = self.detected_features[j][i]
                points = [features[p][0] for p in corners]
                if not np.isfinite(points).all():
                    # outline of the visible part
                    visible = features[visible_corners(features)].astype(np.float32)
                    points = cv2.convexHull(visible)[:, 0]
                self.polygons[j].append(Path(points))
        # update data browser
        self.loadImagesBrowser()

    def density_cloud_heat_map(self, camera):
        """Function to calculate a density cloud map of the features of all images."""
        return create_heat_map(self.size[camera], self.detected_features[camera])

    def show_moving_features(self, camera, index):
        """Function to represent new desired feature position after click."""
        im = self.img_original[camera][index]
        return create_moving_features_image(
            im,
            self.size[camera],
            self.detected_features[camera],
            index,
            self.index_corner.get(),
            self.new_coord_feature[camera],
        )

    def project_detected_features(self, camera, index, forExtrinsics=False):
        """Function to get the images comparing the original in green and its projection in red.

        The current selected feature index is represented by a circle over the point.
        """
        im = self.img_original[camera][index]
        if forExtrinsics:
            projections = self.projected_stereo[camera]
        else:
            projections = self.projected[camera]
        # images added after the calibration have no projection
        if index >= len(projections):
            projections = []

        return create_projection_image(
            im,
            self.size[camera],
            self.detected_features[camera],
            projections,
            index,
            self.index_corner.get(),
            self.p_height,
            self.p_width,
        )

    def updateBarError(self, k):
        """Function to update the color of the bars in the bar charts depending of the selection.

        The selected bar is red, the others are blue.
        """
        if k == 0:
            index = self.index.get()
        else:
            index = self.index_corner.get()
        for j in range(self.n_cameras):
            # TODO maybe save old index?
            if self.r_error[j]:
                for i in range(len(self.dr[k][j])):
                    if i == index:
                        self.dr[k][j][i].set_color(highlight_color())
                    else:
                        self.dr[k][j][i].set_color("#5095c8")
                self.bar[k][j].draw()

    def loadBarError(self, r_up):
        """Function to update error bar chart."""
        xlabel_names = [self._("Images"), self._("Features")]
        title_names = [self._("RMS Reprojection Error"), self._("Pixel Distance Error")]
        factor_width = [10, 7]
        for k in r_up:
            self.dr[k] = []
            for j in range(self.n_cameras):
                self.ax[k][j].clear()
                style_axes(self.ax[k][j])
                self.dr[k].append([])
                data = None
                m_error = None
                index = None
                # getting error data depending of the chart type
                # (RMS reprojection error or pixel distance error)
                if k == 0:
                    if self.r_error[j]:
                        data = self.r_error[j]
                        m_error = np.mean(data)
                        index = self.index.get()
                else:
                    # images added after the calibration have no error
                    if 0 <= self.index.get() < len(self.r_error_p[j]):
                        # converted to size-1 arrays
                        data = self.r_error_p[j][self.index.get()].T[0]
                        index = self.index_corner.get()

                if data is not None:
                    # defining bars of the chart #
                    ind = np.arange(len(data))
                    # height of bars correspond to the list of data errors
                    rects = self.ax[k][j].bar(ind, data, align="center")
                    # set bars color according to index of selected image
                    for rect, i in zip(rects, ind):
                        rect.set_label(i + 1)
                        if i == index:
                            rect.set_color(highlight_color())
                        else:
                            rect.set_color("#5095c8")
                        self.dr[k][j].append(rect)
                    # set tick of labels for the x and y axes
                    self.ax[k][j].set_xticks(ind)
                    if self.ax[k][j].patches:
                        self.ax[k][j].set_xticklabels(
                            tuple(ind + 1),
                            rotation=65,
                            size=self.ax[k][j].patches[0].get_width() * factor_width[k],
                        )
                        # draw to update, necessary to keep changes
                        self.bar[k][j].draw()
                        y_ticks = self.ax[k][j].get_yticks()
                        self.ax[k][j].set_yticks(y_ticks)
                        self.ax[k][j].set_yticklabels(
                            [item.get_text() for item in self.ax[k][j].get_yticklabels()], size=10
                        )
                    # create dashed line for RMS reprojection mean
                    if k == 0:
                        self.ax[k][j].axhline(
                            y=m_error, color=text_color().name(), linestyle="--", label="z"
                        )
                    title = title_names[k]
                    if k == 0:
                        title += self._(", mean %.3f") % m_error
                    # inform about the not updated of the chart when applies
                    if self.update:
                        self.ax[k][j].set_title(title, fontsize=10)
                    else:
                        self.ax[k][j].set_title(
                            title + self._(" (Not Updated)"), color=highlight_color(), fontsize=10
                        )
                # for empty error data, only set the chart titles
                else:
                    self.ax[k][j].set_title(title_names[k], fontsize=10)
                # set names of labels for the x and y axes
                self.ax[k][j].set_xlabel(xlabel_names[k], fontsize=7)
                self.ax[k][j].set_ylabel(self._("Pixels"), fontsize=7)
                # set size chart and re draw the bars
                self.ax[k][j].autoscale(tight=True)
                self.f[k][j].tight_layout()  # Adjust size
                self.bar[k][j].draw()

    def update_chart_colors(self):
        """Function to draw the charts with the colors of the theme."""
        for axes, canvases in zip(self.ax, self.bar):
            for ax, canvas in zip(axes, canvases):
                style_axes(ax)
                canvas.draw_idle()
        if self.n_cameras:
            self.loadBarError([0, 1])

    def on_press(self, event, i, j):
        """Function to update the selected pose after a click on a bar of a chart.

        j is camera, i is graphic. TODO: Maybe change logic? (easier to understand...).
        """
        # checks if a calibration has already succeed
        if self.camera_matrix[0][0][0] != 0:  # Fx is zero only when reset
            b_continue = False
            for rect in self.dr[i][j]:
                if event.inaxes == rect.axes:
                    b_continue = True
                    break
            if b_continue:
                # compares if the click is inside the bar,
                # for each bar in the chart
                for rect in self.dr[i][j]:
                    contains, _ = rect.contains(event)
                    # update for the selected bar
                    if contains:
                        self.updateSelectionperclick(int(rect.get_label()), i)
                        break
