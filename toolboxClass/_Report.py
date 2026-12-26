import datetime
import io
import logging
import os
import platform
from types import SimpleNamespace

import cv2
import matplotlib
import numpy as np
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel

from toolboxClass.fixed_functions import PARAMETERS, parameters_from_matrices
from toolboxClass.miscTools.misc_tools import rotation_to_euler
from toolboxClass.miscTools.report_page import MARGIN, WIDTH, Document
from toolboxClass.miscTools.scene_plot import CAMERA_COLORS, PERSPECTIVE, TOP, ScenePlot
from toolboxClass.miscTools.widgets import push_button
from toolboxClass.report_functions import (
    distortion_map,
    field_of_view,
    image_coverage,
    mean_differences,
    noticeable_images,
    rms_of_images,
    target_tilts,
    visible_differences,
)
from toolboxClass.version import __version__

logging.basicConfig(level=logging.ERROR)

CONTENT_WIDTH = WIDTH - 2 * MARGIN
HIGHLIGHT = "#9a1046"
FIXED = "#00705a"
MM_PER_M = 1000
# larger images are reduced for the report
MAX_IMAGE_WIDTH = 1000


def style_chart(axes, title, x_label="", y_label=""):
    axes.set_title(title, fontsize=8.5)
    axes.set_xlabel(x_label, fontsize=7, labelpad=2)
    axes.set_ylabel(y_label, fontsize=7, labelpad=2)
    axes.tick_params(labelsize=6.5, width=0.5, length=2.5)
    for spine in axes.spines.values():
        spine.set_linewidth(0.5)


def show_image_area(axes, size):
    """Use the coordinates of the image."""
    axes.set_xlim(0, size[1])
    axes.set_ylim(size[0], 0)
    axes.set_aspect("equal")


class Mixin:
    """Calibration report as PDF."""

    def export_report(self):
        """Function to save a report with all results of the calibration."""
        name = self._("calibration_report") + datetime.date.today().strftime("_%Y-%m-%d")
        filename = self.ask_new_file(name, self._("PDF files"), "pdf")
        if not filename:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            # an existing file is kept when the report can not be created
            content = io.BytesIO()
            self.create_report().save(content)
            with open(filename, "wb") as f:
                f.write(content.getvalue())
        except OSError as e:
            logging.error("%s", e)
            error = e
        else:
            error = None
        finally:
            QApplication.restoreOverrideCursor()
        if error is not None:
            message = self._("The report can not be saved:\n%s") % (error.strerror or error)
            self.popup_error(self._("Calibration report"), message)
        else:
            self.report_popup(filename)

    def report_popup(self, filename):
        """Function to create popup after saving the report, to open it."""

        def show():
            self.popup.close()
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(filename)):
                self.popup_error(
                    self._("Calibration report"),
                    self._("The report can not be opened:\n%s") % filename,
                )

        layout = self.create_popup(self._("Calibration report"))
        layout.addWidget(QLabel(self._("The report was saved:\n%s") % filename))
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(push_button(self._("Open"), show))
        row.addWidget(push_button(self._("Close"), self.popup.close))
        self.show_popup()

    def create_report(self):
        """Function to create the report, returns the Document."""
        title = self._("Calibration Report")
        program = "%s %s" % (self._("MRT Camera Calibration Toolbox"), __version__)
        # independent of the settings of the user
        with matplotlib.rc_context({"font.family": "sans-serif", "text.usetex": False}):
            doc = Document(title, program)
            data = self.collect_report_data()
            doc.y += 16
            doc.write(MARGIN, doc.y, title, size=20, weight="bold")
            doc.y += 8
            self.report_summary(doc, data)
            self.report_intrinsics(doc, data)
            if self.n_cameras == 2:
                self.report_extrinsics(doc, data)
            self.report_errors(doc, data)
            self.report_coverage(doc, data)
            self.report_positions(doc, data)
            if data.n_groups > 1:
                self.report_groups(doc, data)
            self.report_images(doc, data)
            if self._("Images") in self.pattern_load.get():
                self.report_examples(doc, data)
            self.report_exact_values(doc)
            doc.finish()
        return doc

    def collect_report_data(self):
        """Function to calculate the values used by several parts of the report."""
        # images added after the calibration have no results
        n = len(self.r_error[0])
        cameras = range(self.n_cameras)
        # the errors of two cameras include the transformation between them
        projected = self.projected_stereo if self.n_cameras == 2 else self.projected
        features = [self.detected_features[j][:n] for j in cameras]
        targets = [t[:n] for t in self.target_positions()]
        info = self.calibration_info
        return SimpleNamespace(
            n=n,
            info=info,
            # there are no results of groups for loaded parameters
            n_groups=info["n_groups"] if self.can_export_all else 0,
            features=features,
            projected=projected,
            errors=[np.array(self.r_error[j]) for j in cameras],
            own_errors=[rms_of_images(features[j], self.projected[j]) for j in cameras],
            differences=[visible_differences(features[j], projected[j]) for j in cameras],
            distortion=[
                distortion_map(self.camera_matrix[j], self.dist_coefs[j], self.size[j])
                for j in cameras
            ],
            names=[[os.path.basename(p) for p in self.paths[j][:n]] for j in cameras],
            targets=targets,
            distances=targets[0][:, :, 2].mean(axis=1),
            tilts=target_tilts(targets[0]),
            # distance between the same points calculated with both cameras
            target_errors=np.linalg.norm(targets[0] - targets[-1], axis=2).mean(axis=1) * MM_PER_M,
        )

    def names_of_cameras(self):
        return [self._("Camera %d") % (j + 1) for j in range(self.n_cameras)]

    def camera_title(self, camera, title):
        """Function to add the camera to the title of a chart, only when there are two."""
        return "%s: %s" % (self.names_of_cameras()[camera], title) if self.n_cameras == 2 else title

    # parts of the report

    def report_summary(self, doc, data):
        """Function to add the most important facts."""
        info = data.info
        notices = []
        if not self.update:
            notices.append(
                self._(
                    "The images or features were changed after this calibration. The parameters "
                    "belong to the previous state, calibrate again to update them."
                )
            )
        for j, name in enumerate(self.names_of_cameras()):
            images = [data.names[j][i] for i in noticeable_images(data.errors[j])]
            if images:
                notices.append(
                    self._("%s: the error of these images is more than twice the median: %s")
                    % (name, ", ".join(images[:10]) + (", \u2026" if len(images) > 10 else ""))
                )
        doc.heading(self._("Summary"))
        if notices:
            doc.notice(notices)

        if info["n_groups"] == 1:
            method = self._("one group with %d images") % info["group_size"]
        elif info["n_groups"]:
            method = self._("mean of %d groups with %d images each") % (
                info["n_groups"],
                info["group_size"],
            )
        else:
            method = self._("parameters loaded from file")
        rows = [
            (self._("Calibrated"), info["date"].strftime("%Y-%m-%d %H:%M")),
            (self._("Report created"), datetime.datetime.now().strftime("%Y-%m-%d %H:%M")),
            (self._("Cameras"), str(self.n_cameras)),
            (self._("Target"), self.describe_target()),
            (self._("Images per camera"), "%d" % info["n_images"]),
            (self._("Method"), method),
            (self._("Options"), ", ".join(info["options"]) or self._("none")),
            (self._("Distance of the targets"), "%.3f - %.3f m" % self.limits(data.distances)),
            (self._("Tilt of the targets"), "%.1f - %.1f\u00b0" % self.limits(data.tilts)),
        ]
        if self.n_cameras == 2:
            rows += [
                (self._("RMS error of both cameras"), "%.4f px" % self.rms[2]),
                (self._("Camera distance"), "%.3f mm" % np.linalg.norm(self.T_stereo)),
                (
                    self._("Mean difference of the targets"),
                    self._("%.3f mm between both cameras") % data.target_errors.mean(),
                ),
            ]
        doc.table(rows, [170, CONTENT_WIDTH - 170], align=["left", "left"])

        # one column for each camera
        def row(text, function):
            return [text, *(function(j) for j in range(self.n_cameras))]

        lengths = [np.linalg.norm(d, axis=1) for _, d in data.differences]
        rows = [
            row(self._("Image size"), lambda j: "%d x %d px" % self.size[j][::-1]),
            row(self._("RMS error"), lambda j: "%.4f px" % self.rms[j]),
            row(self._("Median error"), lambda j: "%.4f px" % np.median(lengths[j])),
            row(self._("95 % of the errors below"), lambda j: "%.4f px" % self.p95(lengths[j])),
            row(self._("Largest error"), lambda j: "%.4f px" % lengths[j].max()),
            row(self._("Number of features"), lambda j: "%d" % len(lengths[j])),
            row(
                self._("Image fields with features"),
                lambda j: "%.0f %%" % (100 * image_coverage(data.features[j], self.size[j])),
            ),
            row(
                self._("Field of view"),
                lambda j: (
                    "%.2f\u00b0 x %.2f\u00b0"
                    % tuple(field_of_view(self.camera_matrix[j], self.size[j]))
                ),
            ),
            row(self._("Largest distortion"), lambda j: "%.2f px" % data.distortion[j][2].max()),
        ]
        doc.table(rows, [170] + [130] * self.n_cameras, ["", *self.names_of_cameras()], bold=[1])
        text = self._("Error: distance between a detected feature and its calculated position.")
        if self.n_cameras == 2:
            text += " " + self._(
                "It is calculated with the position of the target seen by the other camera."
            )
        text += " " + self._(
            "Image fields: the image is divided into 10 x 10 fields, those without features are "
            "not covered by the calibration."
        )
        doc.text(text, size=7.5)

    @staticmethod
    def limits(values):
        return float(np.min(values)), float(np.max(values))

    @staticmethod
    def p95(values):
        return np.percentile(values, 95)

    def report_intrinsics(self, doc, data):
        """Function to add the camera matrices and distortion coefficients."""
        doc.heading(self._("Intrinsic parameters"), needed=170)
        header = [""]
        columns = []
        for j, name in enumerate(self.names_of_cameras()):
            header += [name, self._("SD")]
            values = parameters_from_matrices(self.camera_matrix[j], self.dist_coefs[j])
            deviations = parameters_from_matrices(self.dev_camera_matrix[j], self.dev_dist_coefs[j])
            columns.append((values, deviations))
        # the results of the program use these names
        shown = {"p1": "k3 (p1)", "p2": "k4 (p2)", "k3": "k5 (k3)"}
        rows, colors = [], {}
        for i, name in enumerate(PARAMETERS):
            pixels = name[0] in "fc"
            rows.append([shown.get(name, name) + (" (px)" if pixels else "")])
            for j, (values, deviations) in enumerate(columns):
                number = "%.4f" if pixels else "%.6f"
                fixed = name in self.fixed_names[j]
                rows[-1].append(number % values[name])
                if fixed:
                    rows[-1].append(self._("fixed"))
                    colors[i, 2 * j + 1] = colors[i, 2 * j + 2] = FIXED
                else:
                    rows[-1].append(number % deviations[name] if data.n_groups > 1 else "-")
        doc.table(rows, [100] + [95, 75] * self.n_cameras, header, colors)
        texts = [self._("SD: standard deviation of the groups, only available for several groups.")]
        if colors:
            texts.append(self._("Fixed parameters were not changed by the calibration."))
        doc.text(" ".join(texts), size=7.5)

        rows = []
        for j, name in enumerate(self.names_of_cameras()):
            (fx, _, cx), (_, fy, cy) = self.camera_matrix[j][:2]
            height, width = self.size[j]
            rows.append(
                [
                    name,
                    "%.5f" % (fx / fy),
                    "%+.2f / %+.2f px" % (cx - (width - 1) / 2, cy - (height - 1) / 2),
                ]
            )
        header = ["", "fx / fy", self._("Principal point from the center (x / y)")]
        doc.table(rows, [100, 90, 220], header)

    def report_extrinsics(self, doc, data):
        """Function to add the transformation between the cameras."""
        doc.heading(self._("Extrinsic parameters"), needed=200)
        doc.text(self._("Transformation from camera 1 to camera 2: X2 = R X1 + T"))
        angles = rotation_to_euler(self.R_stereo)
        several = data.n_groups > 1
        T_sd = np.std(self.T_array, axis=0).ravel() if several else None
        lengths = np.linalg.norm(np.reshape(self.T_array, (-1, 3)), axis=1) if several else None
        euler_sd = None
        if several:
            # the smallest difference, angles near to 180 degrees change their sign
            groups = np.array([rotation_to_euler(R) for R in self.R_array])
            difference = (groups - angles + 180) % 360 - 180
            euler_sd = np.std(difference, axis=0)

        def deviation(values, i):
            if self.fixed_extrinsics:
                return self._("fixed")
            return "-" if values is None else "%.4f" % values[i]

        translation = np.ravel(self.T_stereo)
        rows = [
            ["T%s (mm)" % axis, "%.4f" % translation[i], deviation(T_sd, i)]
            for i, axis in enumerate("xyz")
        ]
        length_sd = None if lengths is None else [np.std(lengths)]
        rows.append(
            [
                self._("Camera distance |T| (mm)"),
                "%.4f" % np.linalg.norm(translation),
                deviation(length_sd, 0),
            ]
        )
        for i, axis in enumerate("xyz"):
            name = self._("Euler angle %s (degrees)") % axis
            rows.append([name, "%.4f" % angles[i], deviation(euler_sd, i)])
        colors = {}
        if self.fixed_extrinsics:
            colors = {(i, j): FIXED for i in range(len(rows)) for j in (1, 2)}
        doc.table(rows, [170, 95, 75], ["", self._("Mean"), self._("SD")], colors)
        rows = [
            [self._("Rotation matrix R") if i == 0 else "", *("%.7f" % v for v in r)]
            for i, r in enumerate(self.R_stereo)
        ]
        doc.table(rows, [170, 95, 95, 95])
        doc.text(self._("Order of the Euler angles: R = Rz(z) Ry(y) Rx(x)"), size=7.5)

    def report_errors(self, doc, data):
        """Function to add charts of the reprojection errors."""
        doc.heading(self._("Reprojection errors"), needed=300)
        for j in range(self.n_cameras):
            (axes,) = doc.axes(110)
            errors = data.errors[j]
            colors = [CAMERA_COLORS[j]] * data.n
            for i in noticeable_images(errors):
                colors[i] = HIGHLIGHT
            axes.bar(np.arange(1, data.n + 1), errors, color=colors)
            axes.axhline(self.rms[j], color="black", linestyle="--", linewidth=0.7)
            axes.set_xlim(0.4, data.n + 0.6)
            axes.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=20))
            title = self.camera_title(j, self._("RMS error of each image"))
            style_chart(axes, title, self._("Image"), self._("Pixels"))
        doc.text(
            self._("Dashed: RMS error of all images. Red: more than twice the median."), size=7.5
        )
        for j, (positions, differences) in enumerate(data.differences):
            scatter, histogram, regions = doc.axes(165, 3)
            limit = max(1.05 * np.abs(differences).max(), 1e-6)
            many = len(differences) > 3000
            scatter.plot(
                *differences.T,
                ".",
                markersize=2,
                color=CAMERA_COLORS[j],
                alpha=0.5,
                rasterized=many,
            )
            for line in (scatter.axhline, scatter.axvline):
                line(0, color="black", linewidth=0.5)
            scatter.set_xlim(-limit, limit)
            scatter.set_ylim(limit, -limit)
            scatter.set_aspect("equal")
            for axis in (scatter.xaxis, scatter.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
            title = self.camera_title(j, self._("Errors in x and y"))
            style_chart(scatter, title, self._("x (pixels)"), self._("y (pixels)"))

            histogram.hist(np.linalg.norm(differences, axis=1), bins=40, color=CAMERA_COLORS[j])
            style_chart(
                histogram,
                self._("Distribution of the errors"),
                self._("Error (pixels)"),
                self._("Number of features"),
            )

            centers, means = mean_differences(positions, differences, self.size[j])
            longest = np.linalg.norm(means, axis=1).max()
            # the longest arrow is as long as a region
            scale = max(longest, 1e-9) / (self.size[j][1] / 12)
            regions.quiver(
                *centers.T,
                *means.T,
                angles="xy",
                scale_units="xy",
                scale=scale,
                color=CAMERA_COLORS[j],
                width=0.006,
            )
            show_image_area(regions, self.size[j])
            style_chart(
                regions,
                self._("Mean error by region"),
                self._("longest arrow: %.3f pixels") % longest,
            )
        doc.text(
            self._(
                "The errors of a good calibration are random and around zero. Similar arrows in a "
                "part of the image are systematic errors, e.g. a distortion which is not "
                "described by the parameters."
            ),
            size=7.5,
        )

    def report_coverage(self, doc, data):
        """Function to add the positions of the features and the distortion of the image."""
        doc.heading(self._("Image coverage and lens distortion"), needed=200)
        for j in range(self.n_cameras):
            coverage, distortion = doc.axes(190, 2)
            height, width = self.size[j]
            for features in data.features[j]:
                coverage.plot(
                    *features.reshape(-1, 2).T,
                    ".",
                    markersize=2,
                    color=CAMERA_COLORS[j],
                    rasterized=data.n * features.size > 6000,
                )
            coverage.set_xticks(np.linspace(0, width, 11), minor=True)
            coverage.set_yticks(np.linspace(0, height, 11), minor=True)
            coverage.grid(which="minor", linewidth=0.3)
            show_image_area(coverage, self.size[j])
            style_chart(coverage, self.camera_title(j, self._("Features of all images")))

            x, y, displacement = data.distortion[j]
            if np.isfinite(displacement).all() and np.ptp(displacement) > 1e-9:
                filled = distortion.contourf(x, y, displacement, 12, cmap="viridis")
                lines = distortion.contour(
                    filled, levels=filled.levels[::2], colors="white", linewidths=0.5
                )
                distortion.clabel(lines, fontsize=6, fmt="%.3g")
            show_image_area(distortion, self.size[j])
            title = self.camera_title(j, self._("Displacement by the distortion (pixels)"))
            style_chart(distortion, title)

    def report_positions(self, doc, data):
        """Function to add the 3D view."""
        doc.heading(self._("Positions of the cameras and targets"), needed=260)
        if not all(np.isfinite(t).all() for t in data.targets):
            doc.text(self._("The positions of the targets can not be calculated."))
            return
        axes = doc.axes(240, 2, margins=(4, 16, 4, 4), projection="3d")
        for a, view, title in zip(axes, (PERSPECTIVE, TOP), (self._("Perspective"), self._("Top"))):
            scene = ScenePlot()
            scene.use_axes(a)
            a.set_axis_off()
            # would cover the texts of the other view
            a.patch.set_visible(False)
            a.set_title(title, fontsize=8.5)
            self.draw_scene(scene, data.targets, show_targets=False)
            scene.set_view(view)
        text = self._(
            "Dotted: field of view of camera 1 at the distance of the marker. The numbers are the "
            "images."
        )
        if self.n_cameras == 2:
            text += " " + self._(
                "Filled targets are calculated with camera 1, outlines with camera 2. For a good "
                "calibration they are at the same place."
            )
        doc.text(text, size=7.5)

    def report_groups(self, doc, data):
        """Function to add the results of the groups of images."""
        doc.heading(self._("Results of the groups"), needed=290)
        text = self._(
            "Each point is the result of one averaged group, as difference to the mean except for "
            "the RMS error. A large variation means that the result depends on the selected images."
        )
        if self.n_cameras == 2:
            text += " " + self._("Blue: camera 1, orange: camera 2.")
        doc.text(text)
        names = {"fx": self.fx_array, "fy": self.fy_array, "cx": self.cx_array, "cy": self.cy_array}
        charts = doc.axes(130, 4) + doc.axes(130, 4)
        x = np.arange(1, data.n_groups + 1)
        for axes, (name, values) in zip(charts, names.items()):
            for j in range(self.n_cameras):
                difference = np.asarray(values[j]) - np.mean(values[j])
                axes.plot(x, difference, ".", markersize=3, color=CAMERA_COLORS[j])
            style_chart(axes, "%s (px)" % name, self._("Group"))
        others = [("RMS (px)", self.RMS_array)]
        if self.n_cameras == 2:
            translations = np.reshape(self.T_array, (-1, 3))
            others += [
                ("T%s (mm)" % axis, translations[:, i] - translations[:, i].mean())
                for i, axis in enumerate("xyz")
            ]
        for axes, (name, values) in zip(charts[4:], others):
            axes.plot(x, values, ".", markersize=3, color="#444444")
            style_chart(axes, name, self._("Group"))
        for axes in charts[4 + len(others) :]:
            axes.remove()
        for axes in charts[: 4 + len(others)]:
            axes.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))

    def report_images(self, doc, data):
        """Function to add a table with the results of each image."""
        doc.heading(self._("Images"), needed=80)
        header = [self._("No."), self._("File")]
        n_visible = [[int(np.isfinite(f).all(axis=(1, 2)).sum()) for f in c] for c in data.features]
        stereo = self.n_cameras == 2
        if stereo:
            header += [self._("File 2")]
            header += [self._("RMS 1"), self._("RMS 2"), self._("Own 1"), self._("Own 2")]
        else:
            header += [self._("RMS (px)")]
        header += [self._("Features"), self._("Distance (m)"), self._("Tilt")]
        rows, colors = [], {}
        noticeable = [noticeable_images(e) for e in data.errors]
        for i in range(data.n):
            row = [str(i + 1), *(names[i] for names in data.names)]
            for j in range(self.n_cameras):
                if i in noticeable[j]:
                    colors[i, len(row)] = HIGHLIGHT
                row.append("%.4f" % data.errors[j][i])
            if stereo:
                row += ["%.4f" % e[i] for e in data.own_errors]
            row.append(" / ".join(str(v[i]) for v in n_visible))
            row += ["%.3f" % data.distances[i], "%.1f\u00b0" % data.tilts[i]]
            rows.append(row)
        if stereo:
            widths = [28, 72, 72, 42, 42, 42, 42, 56, 0, 38]
        else:
            widths = [28, 220, 60, 60, 0, 50]
        widths[-2] = CONTENT_WIDTH - sum(widths)
        n_left = 1 + self.n_cameras
        align = ["left"] * n_left + ["right"] * (len(widths) - n_left)
        doc.table(rows, widths, header, colors, align=align)
        if stereo:
            doc.text(
                self._(
                    "RMS: error in pixels with the position of the target seen by the other "
                    "camera. Own: error with the position seen by the same camera, without the "
                    "transformation between the cameras."
                ),
                size=7.5,
            )

    def report_examples(self, doc, data):
        """Function to add the images with the smallest and the largest error."""
        doc.heading(self._("Images with the smallest and largest error"), needed=220)
        for j in range(self.n_cameras):
            height, width = self.size[j]
            chart_height = min(CONTENT_WIDTH / 2 * height / width + 24, 330)
            for axes, i in zip(
                doc.axes(chart_height, 2, margins=(3, 18, 3, 6)),
                (int(np.argmin(data.errors[j])), int(np.argmax(data.errors[j]))),
            ):
                image = self.img_original[j][i]
                step = -(-width // MAX_IMAGE_WIDTH)
                if step > 1:
                    image = cv2.resize(
                        image, (width // step, height // step), interpolation=cv2.INTER_AREA
                    )
                axes.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                    extent=(-0.5, width - 0.5, height - 0.5, -0.5),
                )
                style = {"linestyle": "none", "markeredgewidth": 0.6, "markerfacecolor": "none"}
                for points, marker, size, color in (
                    (data.features[j][i], "o", 4, "#30a0ff"),
                    (data.projected[j][i], "+", 4, "#ff2060"),
                ):
                    axes.plot(
                        *np.reshape(points, (-1, 2)).T,
                        marker=marker,
                        markersize=size,
                        markeredgecolor=color,
                        **style,
                    )
                show_image_area(axes, self.size[j])
                name = self._("image %d, RMS %.3f px") % (i + 1, data.errors[j][i])
                style_chart(axes, self.camera_title(j, name))
                axes.set_xticks([])
                axes.set_yticks([])
        doc.text(
            self._("Circles: detected features, crosses: calculated positions."),
            size=7.5,
        )

    def report_exact_values(self, doc):
        """Function to add all parameters with all decimals and the used versions."""
        doc.heading(self._("Values for OpenCV"), needed=120 * self.n_cameras)
        doc.text(self._("Distortion coefficients in the order k1, k2, p1, p2, k3."))

        def add(name, values):
            values = np.atleast_2d(np.asarray(values, float))
            rows = [", ".join("%.10g" % v for v in row) for row in values]
            doc.reserve(12 * len(rows))
            for i, row in enumerate(rows):
                start = "%s = [" % name if i == 0 else " " * (len(name) + 4)
                if len(rows) > 1:
                    row = "[%s]" % row
                doc.y += 12
                end = "]" if i == len(rows) - 1 else ","
                doc.write(MARGIN, doc.y - 3, start + row + end, family="monospace", size=7.5)
            doc.y += 4

        for j in range(self.n_cameras):
            add("camera_matrix_%d" % (j + 1), self.camera_matrix[j])
            add("dist_coefs_%d" % (j + 1), np.ravel(self.dist_coefs[j]))
        if self.n_cameras == 2:
            add("R", self.R_stereo)
            add("T", np.ravel(self.T_stereo))
        doc.text(
            self._("Created with: %s")
            % ", ".join(
                (
                    "%s %s" % (self._("MRT Camera Calibration Toolbox"), __version__),
                    "OpenCV %s" % cv2.__version__,
                    "NumPy %s" % np.__version__,
                    "Python %s" % platform.python_version(),
                )
            ),
            size=7.5,
        )
