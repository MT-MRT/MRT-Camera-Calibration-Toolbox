"""Tests of the complete application, the windows are not shown."""

import os
import re
import shutil
import sys
import warnings

import cv2
import generate_examples as ge
import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QHelpEvent,
    QIcon,
    QImage,
    QPainter,
    QPalette,
    QPixmap,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QGraphicsEllipseItem,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QToolTip,
)

import toolboxClass._Calibration
import toolboxClass._Export
import toolboxClass._Load
from toolboxClass.calibration_functions import run_clustering_calibration
from toolboxClass.export_functions import format_extrinsics, format_intrinsics
from toolboxClass.miscTools.misc_tools import rotation_to_euler, set_number
from toolboxClass.miscTools.plot_patterns import chessboard_layout
from toolboxClass.miscTools.qt_plugins import restore_library_path
from toolboxClass.miscTools.scaling import automatic_scaling
from toolboxClass.miscTools.settings import load_settings, load_theme, open_settings
from toolboxClass.miscTools.theme import apply_theme, background_color, fixed_color, is_dark
from toolboxClass.miscTools.variables import Variable
from toolboxClass.miscTools.widgets import PatternCanvas, VariableLabel
from toolboxClass.version import __version__

MONO = "chessboard_640x480"
STEREO = "stereo_640x480_320x240"
PARTIAL = "radon_partial_1280x720"
STEREO_PARTIAL = "stereo_radon_partial"
CONTROL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier


def files(folder, *indices):
    return [os.path.join(folder, "img_%02d.png" % i) for i in indices]


def copy(folder, target, *indices):
    """Copy some images to a new folder."""
    target.mkdir(parents=True, exist_ok=True)
    for f in files(folder, *indices):
        shutil.copy(f, target)
    return target


# workflow


@pytest.mark.parametrize("quality", ge.QUALITIES)
@pytest.mark.parametrize("name", list(ge.DATASETS))
def test_import_and_calibrate(app, examples, name, quality):
    app.start(name)
    app.add_folders(*examples(name, quality))
    assert app.gui.n_total.get() == ge.N_IMAGES
    app.calibrate()
    for j, camera in enumerate(ge.DATASETS[name].cameras):
        assert abs(app.gui.camera_matrix[j][0][0] / camera.fx - 1) < 0.03
        assert 0 < app.gui.rms[j] < 0.5
    assert app.gui.RMS_array[0] < 0.5
    assert not app.errors


# partially visible targets


@pytest.mark.parametrize("name", [PARTIAL, STEREO_PARTIAL])
def test_partial_target(app, examples, tmp_path, name):
    d = ge.DATASETS[name]
    gui = app.gui
    app.select_session_folders(*examples(name))
    gui.pattern_type.set("Radon Chessboard")
    gui.partial_target.set(True)
    gui.pattern_width.set(d.width)
    gui.pattern_height.set(d.height)
    gui.feature_distance.set(d.distance)
    # the position of the dots has to be known
    assert not gui.btn_start.isEnabled()
    gui.btn_dots.click()
    # found in the only image with the complete target
    assert len(gui.target_dots) == 3 and "is known" in gui.label_dots.text()
    gui.btn_start.click()
    assert gui.n_total.get() == ge.N_IMAGES
    app.close_popup()
    app.calibrate()
    if name == STEREO_PARTIAL:
        true = ge.DATASETS[name].stereo
        assert np.allclose(gui.R_stereo, true.R, atol=0.01)
        assert np.allclose(gui.T_stereo, true.T, atol=1.5)
    # all views can handle hidden corners
    for i in range(gui.tabs.count()):
        gui.tabs.setCurrentIndex(i)
        for index in (0, ge.COMPLETE_IMAGE):
            app.click(index)
    gui.tabs.setCurrentIndex(1)
    app.click(0)
    # an image is found by a click on the visible part of its target
    features = gui.detected_features[0][0]
    center = np.nanmean(features, axis=0)[0]
    assert gui.polygons[0][0].contains_point(center)
    # move a visible and add a hidden corner
    gui.act_move_feature.setChecked(True)
    gui.select_tool(gui.act_move_feature)
    hidden = int(np.argwhere(np.isnan(features[:, 0, 0]))[0, 0])
    gui.index_corner.set(hidden)
    gui.updatePicture()
    gui.new_coord_feature[0] = [[20.0, 30.0]]
    gui.updatePicture()
    gui.change_position_feature()
    assert gui.detected_features[0][0][hidden].tolist() == [[20, 30]]
    assert not app.errors


@pytest.mark.parametrize("name", [PARTIAL, STEREO_PARTIAL])
def test_partial_target_with_entered_dots(app, examples, tmp_path, name):
    others = [i for i in range(ge.N_IMAGES) if i != ge.COMPLETE_IMAGE]
    folders = [
        copy(f, tmp_path / str(j), *others) for j, f in enumerate(examples(name, "imperfect"))
    ]
    app.gui.add_session_popup()
    d = ge.DATASETS[name]
    gui = app.gui
    gui.pattern_type.set("Radon Chessboard")
    gui.partial_target.set(True)
    gui.pattern_width.set(d.width)
    gui.pattern_height.set(d.height)
    gui.feature_distance.set(d.distance)
    gui.mode_stereo.set(len(d.cameras) == 2)
    app.update()
    assert gui.label_dots.isVisible() and "complete target" in gui.label_dots.text()
    # there are no images to detect them
    assert not gui.btn_dots.isEnabled() and not gui.btn_start.isEnabled()
    # the reason is highlighted
    red = QColor("#ff7b72" if is_dark() else "red")

    def color():
        return gui.label_dots.palette().color(QPalette.ColorRole.WindowText)

    assert color() == red

    def click(column, row):
        size = gui.c_pattern.width()
        step, left, top = chessboard_layout(d.width, d.height, size, size)
        x, y = left + (column + 1.5) * step, top + (row + 1.5) * step
        app.click_panel(gui.c_pattern.viewport(), round(x), round(y))

    # the outer squares have no dots
    click(-1, 0)
    assert not gui.target_dots
    click(5, 3)
    click(5, 4)
    assert "2 of 3" in gui.label_dots.text()
    gui.add_session()
    assert gui.n_cameras == 0
    click(5, 5)
    assert "one line" in gui.label_dots.text()
    gui.add_session()
    assert gui.n_cameras == 0
    # remove the last one, a fourth one is ignored
    click(5, 5)
    click(6, 4)
    click(8, 4)
    assert gui.target_dots == set(ge.RADON_MARKERS)
    assert color() != red
    assert len(ovals(gui.c_pattern)) == 14 + 8 + 3
    assert gui.btn_start.isEnabled()
    gui.add_session()
    app.add_folders(*folders)
    assert gui.n_total.get() == ge.N_IMAGES - 1
    app.calibrate()
    for j, camera in enumerate(d.cameras):
        assert abs(gui.camera_matrix[j][0][0] / camera.fx - 1) < 0.02
    assert not app.errors


def test_partial_target_with_unknown_dots(app, examples, tmp_path):
    folder = copy(examples(PARTIAL)[0], tmp_path / "a", 0, 1)
    gui = app.gui
    app.select_session_folders(folder)
    gui.pattern_type.set("Radon Chessboard")
    gui.partial_target.set(True)
    gui.pattern_width.set(14)
    gui.pattern_height.set(9)
    gui.btn_dots.click()
    assert "Click on the three squares" in gui.label_dots.text()
    assert not gui.target_dots and not gui.btn_start.isEnabled() and gui.btn_dots.isEnabled()
    gui.add_session()
    assert gui.n_cameras == 0
    # not needed for a complete target
    gui.partial_target.set(False)
    assert gui.btn_start.isEnabled() and not gui.btn_dots.isVisible()
    assert not app.errors


def test_partial_target_too_few_common_corners(app, examples, monkeypatch):
    app.start(STEREO_PARTIAL)
    app.gui.target_dots = set(ge.RADON_MARKERS)
    detect = toolboxClass._Load.detect_partial_target
    calls = []

    def detect_half(*args):
        features = detect(*args)
        # both cameras see another half of the target
        half = slice(60, None) if len(calls) % 2 else slice(None, 60)
        features[half] = np.nan
        calls.append(1)
        return features

    monkeypatch.setattr(toolboxClass._Load, "detect_partial_target", detect_half)
    app.add_folders(*examples(STEREO_PARTIAL))
    assert len(calls) == 2 * ge.N_IMAGES
    assert app.gui.n_total.get() == 0


def test_partial_target_only_for_radon(app):
    gui = app.gui
    gui.add_session_popup()
    app.update()
    assert not gui.frm_partial.isVisible()
    gui.pattern_type.set("Radon Chessboard")
    assert gui.frm_partial.isVisible()
    gui.partial_target.set(True)
    gui.target_dots = set(ge.RADON_MARKERS)
    # another size has the dots at another position
    gui.pattern_width.set(12)
    assert not gui.target_dots
    gui.pattern_type.set("Chessboard")
    assert not gui.frm_partial.isVisible()
    gui.add_session()
    assert not gui.m_partial


def test_detect_from_images_finds_dots(app, examples):
    app.select_session_folders(examples("radon_1280x720")[0])
    app.gui.detect_pattern()
    assert len(app.gui.target_dots) == 3
    app.gui.partial_target.set(True)
    app.update()
    assert "is known" in app.gui.label_dots.text()


def test_export_and_import_hidden_corners(app, examples, tmp_path):
    app.start(PARTIAL)
    app.add_folders(*examples(PARTIAL))
    app.calibrate()
    expected = app.gui.camera_matrix[0].copy()
    gui = app.gui
    toolboxClass._Export.export_features_to_folder(
        gui.object_pattern, gui.detected_features, gui.paths, 1, str(tmp_path), [str(tmp_path)]
    )
    points = [np.fromfile(tmp_path / ("f_%d.txt" % i), np.float32, sep=",") for i in range(8)]
    result, _ = run_clustering_calibration(
        [gui.object_pattern] * 8,
        [[p.reshape(-1, 1, 2) for p in points]],
        gui.size,
        1,
        False,
        0,
        8,
        8,
        1,
    )
    assert np.isnan(points[0]).any()
    assert np.allclose(result["camera_matrix"][0], expected, atol=0.1)


# orientation of the images


def test_square_images_are_not_rotated(app, examples):
    name = "chessboard_600x600"
    app.start(name)
    app.add_folders(*examples(name))
    assert np.array_equal(app.gui.img_original[0][0], cv2.imread(app.gui.paths[0][0], 0))
    app.calibrate()
    true = ge.camera_matrix(ge.DATASETS[name].cameras[0])
    assert np.allclose(app.gui.camera_matrix[0], true, atol=6)
    assert not app.errors


def test_portrait_images_are_rotated(app, examples, tmp_path):
    image = ge.read_image(files(examples(MONO)[0], 0)[0])
    cv2.imwrite(str(tmp_path / "portrait.png"), cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
    app.start(MONO)
    app.add_files(tmp_path / "portrait.png")
    assert np.array_equal(app.gui.img_original[0][0], image)


# pattern types


@pytest.mark.parametrize("language", ["en", "de"])
def test_radon_chessboard_for_normal_target(make_app, examples, monkeypatch, language):
    def classic(*args, **kwargs):
        raise AssertionError("classic chessboard detector used")

    app = make_app(language)
    app.start(MONO, pattern=app.gui._("Radon Chessboard"))
    monkeypatch.setattr(cv2, "findChessboardCorners", classic)
    app.add_files(*files(examples(MONO)[0], *range(6)))
    app.calibrate()
    assert app.gui.n_total.get() == 6
    assert abs(app.gui.camera_matrix[0][0][0] / 700 - 1) < 0.03
    assert app.gui.RMS_array[0] < 0.5


def ovals(canvas):
    return [i for i in canvas.scene().items() if isinstance(i, QGraphicsEllipseItem)]


def drawing(canvas):
    """Return the gray values of a drawing."""
    image = canvas.grab().toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    # copied, as the memory belongs to the image
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1)
    return rows[:, : image.width()].copy()


@pytest.mark.parametrize("pattern", ["Chessboard", "Radon Chessboard"])
def test_drawing_of_chessboards(app, pattern):
    """The drawing looks like the printed target."""
    gui = app.gui
    width, height = 14, 9
    gui.pattern_type.set(pattern)
    gui.pattern_width.set(width)
    gui.pattern_height.set(height)
    gui.target_dots = set(ge.RADON_MARKERS)
    gui.check_errors_and_plot()
    app.update()
    image = drawing(gui.c_pattern)
    step, left, top = chessboard_layout(width, height, *image.shape[::-1])
    # between the circles at the corners
    for column in range(1, width):
        for row in range(1, height):
            x, y = left + (column + 0.5) * step, top + (row + 0.1) * step
            assert image[int(y), int(x)] == (255 if (column + row) % 2 else 0)
    # the border is round for the radon target
    radon = pattern == "Radon Chessboard"
    assert image[top + 1, left + 1] == (255 if radon else 0)
    assert image[top + step // 2, left + step // 2] == 0
    # white dots on black squares and a black one on the white square
    colors = [
        image[int(top + (row + 1.5) * step), int(left + (column + 1.5) * step)]
        for column, row in sorted(ge.RADON_MARKERS)
    ]
    squares = [0 if (column + row) % 2 == 0 else 255 for column, row in sorted(ge.RADON_MARKERS)]
    assert [bool(c) for c in colors] == [bool(s) != radon for s in squares]
    assert not app.errors


@pytest.mark.parametrize("pattern", ["Chessboard", "Asymmetric Grid", "Symmetric Grid"])
@pytest.mark.parametrize("width, height", [(120, 6), (9, 120), (10**6, 10**6)])
def test_preview_of_large_pattern(app, pattern, width, height):
    app.gui.pattern_type.set(pattern)
    app.gui.pattern_width.set(width)
    app.gui.pattern_height.set(height)
    app.update()
    assert not app.errors
    # the preview is back for a size that can be drawn
    app.gui.pattern_width.set(9)
    app.gui.pattern_height.set(6)
    assert ovals(app.gui.c_pattern)


@pytest.mark.parametrize(
    "language, name",
    [
        ("en", MONO),
        ("de", "radon_1280x720"),
        ("en", "asymmetric_640x480"),
        ("de", "symmetric_800x600"),
        ("de", STEREO),
    ],
)
def test_detect_pattern(make_app, examples, language, name):
    app = make_app(language)
    d = ge.DATASETS[name]
    gui = app.gui
    assert not gui.btn_detect.isEnabled()
    app.select_session_folders(*examples(name))
    gui.feature_distance.set(12.5)
    gui.btn_detect.click()
    assert gui.pattern_type.get() == gui._(d.pattern)
    assert (gui.pattern_width.get(), gui.pattern_height.get()) == (d.width, d.height)
    # can not be detected, keep the entered value
    assert gui.feature_distance.get() == 12.5
    assert gui.btn_detect.isEnabled()
    # the images are imported with the detected values
    gui.btn_start.click()
    assert gui.n_total.get() == ge.N_IMAGES and gui.n_cameras == len(d.cameras)
    assert not app.errors


def test_detect_pattern_without_target(app, tmp_path):
    cv2.imwrite(str(tmp_path / "gray.png"), np.full((480, 640), 128, np.uint8))
    (tmp_path / "broken.png").write_bytes(b"no image")
    app.select_session_folders(tmp_path)
    app.gui.btn_detect.click()
    assert app.gui.label_detect.text() == "No target detected"
    assert app.gui.pattern_type.get() == "Chessboard"
    assert (app.gui.pattern_width.get(), app.gui.pattern_height.get()) == (9, 6)
    assert not app.errors


@pytest.mark.parametrize("button", ["btn_detect", "btn_dots"])
def test_popup_closed_during_detection(app, examples, monkeypatch, button):
    monkeypatch.setattr(toolboxClass._Load, "detect_target", lambda im: ("Symmetric Grid", 7, 6))
    monkeypatch.setattr(toolboxClass._Load, "find_dots", lambda im, w, h: None)
    app.select_session_folders(examples(MONO)[0])
    app.gui.pattern_type.set("Radon Chessboard")
    app.gui.partial_target.set(True)
    # is executed as soon as the detection updates the GUI
    QTimer.singleShot(0, app.popup.close)
    getattr(app.gui, button).click()
    app.update()
    assert not app.popup.isVisible() and not app.gui.detecting
    assert app.gui.pattern_type.get() == "Radon Chessboard"
    assert not app.errors


def test_no_start_during_detection(app, examples, monkeypatch):
    states = []

    def detect(im):
        gui = app.gui
        states.append((gui.btn_start.isEnabled(), gui.btn_detect.isEnabled()))
        gui.add_session()
        return "Chessboard", 9, 6

    monkeypatch.setattr(toolboxClass._Load, "detect_target", detect)
    app.select_session_folders(examples(MONO)[0])
    app.gui.btn_detect.click()
    assert states == [(False, False)] * ge.N_IMAGES
    assert app.gui.n_cameras == 0 and app.gui.btn_start.isEnabled()
    assert not app.errors


# folders of a new session


def test_folders_of_new_session(app, examples, tmp_path):
    gui = app.gui
    cam1, cam2 = examples(STEREO)
    fewer = copy(cam2, tmp_path / "fewer", 0, 1)
    empty = tmp_path / "empty"
    empty.mkdir()

    def message(*folders):
        for j, folder in enumerate(folders):
            gui.set_session_folder(j, str(folder))
        valid = gui.btn_start.isEnabled()
        assert valid == gui.is_session_valid() == (not gui.folder_error())
        assert gui.btn_detect.isEnabled() == (valid and any(folders))
        return gui.label_folders.text()

    # without folders
    assert "Optional" in gui.label_folders.text() and gui.btn_start.isEnabled()
    button, name, remove = gui.folder_rows[1]
    assert not button.isVisible() and not name.isVisible() and not remove.isVisible()
    assert "camera 1 has no valid files" in message(empty)
    assert "camera 1 has no valid files" in message(tmp_path / "missing")
    assert message(cam1) == "" and "(8 files)" in gui.folder_rows[0][1].text()
    # stereo needs another one
    gui.mode_stereo.set(True)
    assert button.isVisible() and name.isVisible() and not remove.isVisible()
    assert "for both cameras" in message(cam1, "")
    assert "different folders" in message(cam1, cam1)
    assert "same number" in message(cam1, fewer)
    assert "camera 2 has no valid files" in message(cam1, empty)
    gui.add_session()
    assert gui.n_cameras == 0
    # removed by the user
    assert remove.isVisible()
    remove.click()
    gui.folder_rows[0][2].click()
    assert "Optional" in gui.label_folders.text() and gui.btn_start.isEnabled()
    # the second folder is ignored for one camera
    assert "same number" in message(cam1, fewer)
    gui.mode_stereo.set(False)
    assert gui.btn_start.isEnabled()
    gui.btn_start.click()
    assert gui.n_total.get() == ge.N_IMAGES and gui.n_cameras == 1
    app.close_popup()
    # nothing is selected for the next session
    gui.del_all()
    gui.act_new.trigger()
    assert gui.session_folders == ["", ""] and "Optional" in gui.label_folders.text()
    assert not app.errors


def test_cancelled_folder_dialog_keeps_folder(app, examples):
    folder = examples(MONO)[0]
    app.select_session_folders(folder)
    app.choose_folders("")
    app.gui.folder_rows[0][0].click()
    assert app.gui.session_folders[0] == str(folder)
    assert len(app.gui.session_files[0]) == ge.N_IMAGES


def test_radio_buttons_of_new_session(app, examples):
    gui = app.gui
    app.select_session_folders(examples(MONO)[0])
    buttons = {b.text(): b for b in app.popup.findChildren(QRadioButton)}
    assert [t for t, b in buttons.items() if b.isChecked()] == ["Images", "One camera"]
    buttons["Stereo"].click()
    assert gui.mode_stereo.get() and gui.folder_rows[1][0].isVisible()
    buttons["Text"].click()
    # there are no text files in the folder
    assert gui.frm_text.isVisible() and not gui.frm_images.isVisible()
    assert "no valid files" in gui.label_folders.text()
    buttons["Images"].click()
    buttons["One camera"].click()
    assert gui.btn_start.isEnabled() and not gui.frm_text.isVisible()
    assert not app.errors


def popup_texts(app):
    return [label.text() for label in app.popup.findChildren(QLabel)]


def popup_canvas(app):
    return app.popup.findChild(PatternCanvas)


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize(
    "name, n_ovals",
    [
        # chessboards only show the features of the first row and column
        ("radon_1280x720", 14 + 9 - 1),
        ("stereo_radon_converging", 14 + 9 - 1),
        ("asymmetric_640x480", 9 * 4),
        ("symmetric_800x600", 7 * 6),
    ],
)
def test_show_target(make_app, language, name, n_ovals):
    app = make_app(language)
    d = ge.DATASETS[name]
    assert not app.gui.act_target.isEnabled()
    app.start(name)
    app.gui.act_target.trigger()
    app.update()
    one = "One camera" if language == "en" else "Eine Kamera"
    assert popup_texts(app)[1::2] == [
        app.gui._(d.pattern),
        str(d.width),
        str(d.height),
        "%g" % d.distance,
        "Stereo" if d.stereo else one,
    ]
    canvas = popup_canvas(app)
    assert len(ovals(canvas)) == n_ovals
    # everything is visible
    box = canvas.scene().itemsBoundingRect()
    assert box.left() >= -2 and box.top() >= -2
    assert box.right() <= canvas.width() + 2 and box.bottom() <= canvas.height() + 2
    app.close_popup()
    app.gui.del_all()
    assert not app.gui.act_target.isEnabled()
    assert not app.errors


def test_show_large_target(app):
    app.gui.pattern_width.set(10**6)
    app.gui.add_session()
    app.gui.act_target.trigger()
    app.update()
    assert popup_canvas(app).width() < 400
    assert not app.errors


def test_show_target_of_text_session(app, tmp_path):
    path = tmp_path / "points.txt"
    path.write_text("0,0,0,50,0,0,0,100,0,50,100,0")
    app.choose_files(path)
    app.gui.pattern_load.set("Text")
    app.gui.modify_add_session_popup()
    app.gui.load_3D_points()
    app.gui.add_session()
    app.gui.act_target.trigger()
    app.update()
    assert popup_texts(app)[1::2] == ["4", "240", "320", "One camera"]
    canvas = popup_canvas(app)
    boxes = np.array([[i.rect().x(), i.rect().y()] for i in ovals(canvas)])
    # same proportions as the target
    assert np.allclose(np.ptp(boxes[:, 1]), 2 * np.ptp(boxes[:, 0]))
    assert not app.errors


# import of stereo pairs


def test_stereo_repeated_pairs_are_skipped(app, examples, tmp_path):
    cam1, cam2 = examples(STEREO)
    app.start(STEREO)
    app.add_folders(copy(cam1, tmp_path / "a", 0, 1, 2), copy(cam2, tmp_path / "b", 0, 1, 2))
    copy(cam1, tmp_path / "a", 3)
    copy(cam2, tmp_path / "b", 3)
    app.add_folders(tmp_path / "a", tmp_path / "b")
    assert app.names(0) == app.names(1) == ["img_00.png", "img_01.png", "img_02.png", "img_03.png"]
    assert not app.errors


def test_stereo_different_number_of_files(app, examples, tmp_path):
    cam1, cam2 = examples(STEREO)
    app.start(STEREO)
    app.add_folders(copy(cam1, tmp_path / "a", 0, 1), copy(cam2, tmp_path / "b", 0, 1, 2, 3))
    assert app.gui.paths == [[], []]


def test_stereo_second_folder_cancelled(app, examples, tmp_path):
    app.start(STEREO)
    app.add_folders(copy(examples(STEREO)[0], tmp_path / "a", 0, 1), "")
    assert app.gui.paths == [[], []]


def test_stereo_file_repeated_for_one_camera(app, examples, tmp_path):
    cam1, cam2 = examples(STEREO)
    app.start(STEREO)
    app.add_folders(copy(cam1, tmp_path / "a", 0, 1), copy(cam2, tmp_path / "b", 0, 1))
    # first camera: new, new - second camera: repeated, new
    copy(cam2, tmp_path / "b", 3)
    os.remove(tmp_path / "b" / "img_01.png")
    app.add_folders(copy(cam1, tmp_path / "c", 2, 3), tmp_path / "b")
    assert app.names(0) == app.names(1) == ["img_00.png", "img_01.png", "img_03.png"]
    assert not app.errors


def test_stereo_repeated_and_rejected(app, examples, tmp_path):
    cam1, cam2 = examples(STEREO)
    app.start(STEREO)
    app.add_folders(copy(cam1, tmp_path / "a", 0, 1), copy(cam2, tmp_path / "b", 0, 1))
    for i in (2, 3):
        copy(cam1, tmp_path / "a", i)
        copy(cam2, tmp_path / "c", i)
    # images 1 to 3 for both cameras: repeated, no target visible, valid
    os.remove(tmp_path / "a" / "img_00.png")
    copy(cam2, tmp_path / "c", 1)
    cv2.imwrite(str(tmp_path / "c" / "img_02.png"), np.full((240, 320), 255, np.uint8))
    app.add_folders(tmp_path / "a", tmp_path / "c")
    assert app.names(0) == app.names(1) == ["img_00.png", "img_01.png", "img_03.png"]
    assert not app.errors


@pytest.mark.parametrize("language", ["en", "de"])
def test_stereo_import_cancelled(make_app, examples, monkeypatch, language):
    app = make_app(language)
    app.start(STEREO)
    calls = []
    detect = toolboxClass._Load.detect_features
    popupmsg = app.gui.popupmsg

    def detect_and_cancel(*args, **kwargs):
        calls.append(1)
        if len(calls) == 11:
            calls.append(app.button.click())
        return detect(*args, **kwargs)

    def get_button():
        result = popupmsg()
        app.button = result[2]
        return result

    monkeypatch.setattr(toolboxClass._Load, "detect_features", detect_and_cancel)
    monkeypatch.setattr(app.gui, "popupmsg", get_button)
    app.add_folders(*examples(STEREO))
    assert app.names(0) == app.names(1)
    assert 0 < app.gui.n_total.get() < ge.N_IMAGES
    assert not app.errors


@pytest.mark.parametrize("name", [MONO, STEREO])
def test_unreadable_image_is_rejected(app, examples, tmp_path, name):
    folders = [copy(f, tmp_path / str(j), 0, 1, 2) for j, f in enumerate(examples(name))]
    # the first image would define the image size
    (folders[-1] / "img_00.png").write_text("not an image")
    app.start(name)
    app.add_folders(*folders)
    for j in range(len(folders)):
        assert app.names(j) == ["img_01.png", "img_02.png"]
    assert not app.errors


@pytest.mark.parametrize("name", [MONO, STEREO])
def test_import_text_files(app, tmp_path, name):
    d = ge.DATASETS[name]
    points = ge.feature_points(d)
    points = np.column_stack([points, np.zeros(len(points))])
    # only one image size can be entered for text files
    cameras = [d.cameras[0]] * len(d.cameras)
    np.savetxt(tmp_path / "op.txt", points.reshape(-1), newline=",")
    folders = [tmp_path / str(j) for j in range(len(cameras))]
    for j, camera in enumerate(cameras):
        folders[j].mkdir()
        for i, (r, t) in enumerate(ge.poses(name, "perfect")):
            rj, tj = ge.camera_pose(d, r, t, j)
            p = cv2.projectPoints(points, rj, tj, ge.camera_matrix(camera), np.zeros(5))[0]
            np.savetxt(folders[j] / ("f_%d.txt" % i), p.reshape(-1), newline=",")
    app.gui.pattern_load.set("Text")
    app.gui.modify_add_session_popup()
    app.gui.image_width.set(d.cameras[0].size[0])
    app.gui.image_height.set(d.cameras[0].size[1])
    app.gui.load_files[0] = (str(tmp_path / "op.txt"),)
    app.gui.check_errors_and_plot()
    app.gui.mode_stereo.set(len(d.cameras) == 2)
    app.gui.add_session()
    app.add_folders(*folders)
    assert app.gui.n_total.get() == ge.N_IMAGES
    app.calibrate()
    for j, camera in enumerate(cameras):
        assert abs(app.gui.camera_matrix[j][0][0] / camera.fx - 1) < 0.01
    assert not app.errors


@pytest.mark.parametrize("language", ["en", "de"])
def test_import_result_stays_open(make_app, examples, language):
    app = make_app(language)
    app.start(MONO)
    app.choose_folders(examples(MONO)[0])
    app.gui.add_file("f")
    assert app.popup.isVisible()
    app.close_popup()


def test_nothing_imported(app, tmp_path):
    cv2.imwrite(str(tmp_path / "blank.png"), np.full((480, 640), 255, np.uint8))
    app.start(MONO)
    app.add_files(tmp_path / "blank.png")
    assert app.gui.n_total.get() == 0
    assert not app.gui.act_run.isEnabled()
    assert not app.errors


# changing the images after a calibration


@pytest.mark.parametrize("name", [MONO, STEREO])
def test_add_images_after_calibration(app, examples, tmp_path, name):
    folders = examples(name)
    app.start(name)
    app.add_folders(*[copy(f, tmp_path / str(j), *range(5)) for j, f in enumerate(folders)])
    app.calibrate()
    for j, f in enumerate(folders):
        copy(f, tmp_path / str(j), 5, 6)
    app.add_folders(*[tmp_path / str(j) for j in range(len(folders))])
    assert app.gui.n_total.get() == 7
    assert "Not Updated" in app.gui.ax[0][0].get_title()
    app.click(6)
    assert app.gui.index.get() == 6

    # a click besides the bars of the empty chart must not fail
    class Event:
        inaxes = app.gui.ax[1][0]

    app.gui.on_press(Event, 1, 0)

    # images with and without results can be deleted
    app.gui.del_single()
    assert (app.gui.n_total.get(), len(app.gui.r_error[0])) == (6, 5)
    app.click(0)
    app.gui.del_single()
    assert (app.gui.n_total.get(), len(app.gui.r_error[0])) == (5, 4)
    app.calibrate()
    assert len(app.gui.r_error[0]) == 5
    assert "Not Updated" not in app.gui.ax[0][0].get_title()
    assert not app.errors


def test_delete_all_images_after_calibration(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    app.calibrate()
    app.gui.listbox.selectAll()
    app.gui.del_single()
    app.update()
    assert app.gui.n_total.get() == 0
    assert app.gui.index.get() == -1
    assert not app.errors


# export of all calibrations


def test_export_all_after_deleting(app, examples, tmp_path):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    app.calibrate()
    app.click(0)
    app.gui.del_single()
    app.choose_folders(tmp_path)
    app.gui.exportCalibrationParametersIteration()
    samples = (tmp_path / "samples.txt").read_text()
    assert [os.path.basename(p) for p in samples.strip("[]\n").split(",")] == [
        "img_%02d.png" % i for i in range(5)
    ]


def test_export_all_disabled_for_loaded_parameters(app, examples, tmp_path, monkeypatch):
    camera = ge.DATASETS[MONO].cameras[0]
    path = tmp_path / "intrinsics.txt"
    path.write_text(format_intrinsics(ge.camera_matrix(camera), np.zeros((5, 1))))
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    app.gui.how_to_calibrate.set("Load from file")
    app.gui.modify_play_popup()
    app.choose_files(path)
    app.gui.assign_filename(0)
    button.click()
    assert app.gui.rms[0] > 0
    assert app.gui.act_export.isEnabled()
    assert not app.gui.act_export_all.isEnabled()


# results when the calibration popup is opened again

METHODS = ["Calculate from images", "Load from file"]


@pytest.mark.parametrize("method", METHODS)
def test_opening_calibration_keeps_results(app, examples, tmp_path, method):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    app.calibrate()
    matrix = np.array(app.gui.camera_matrix[0])
    rms = app.gui.rms[0]
    app.gui.how_to_calibrate.set(method)
    app.open_calibration()
    # only the selected method is shown
    assert [f.isVisible() for f in (app.gui.frm_load, app.gui.frm_clustering)] == [
        method == METHODS[1],
        method == METHODS[0],
    ]
    app.close_popup()
    assert np.array_equal(app.gui.camera_matrix[0], matrix)
    assert app.gui.rms[0] == rms and len(app.gui.r_error[0]) == 5
    assert app.gui.fx[0].get() != "-"
    assert app.gui.act_export.isEnabled()
    app.choose_folders(tmp_path)
    app.gui.exportCalibrationParametersIteration()
    assert (tmp_path / "fx_cam_1.txt").exists()
    assert not app.errors


@pytest.mark.parametrize("method", METHODS)
def test_invalid_calibration_keeps_old_results(app, examples, method):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    app.calibrate()
    app.gui.del_single()
    app.gui.how_to_calibrate.set(method)
    button = app.open_calibration()
    app.gui.c_r.set(1)  # too small, no file is selected for the other method
    button.click()
    app.close_popup()
    assert len(app.gui.r_error[0]) == 4
    # still from the calibration before deleting the image
    app.gui.loadBarError([0])
    assert "Not Updated" in app.gui.ax[0][0].get_title()


def test_loading_parameters_replaces_results(app, examples, tmp_path, monkeypatch):
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    app.calibrate(k=3, r=6)
    path = tmp_path / "intrinsics.txt"
    path.write_text(format_intrinsics(np.diag([500.0, 510.0, 1.0]), np.zeros((5, 1))))
    app.gui.how_to_calibrate.set("Load from file")
    app.open_calibration()
    app.choose_files(path)
    app.gui.assign_filename(0)
    # nothing of the previous calibration remains
    assert app.gui.camera_matrix[0][0][0] == 500
    assert not np.any(app.gui.camera_matrix[1])
    assert not np.any(app.gui.dev_camera_matrix)
    assert not np.any(app.gui.T_stereo)
    assert not app.gui.act_export.isEnabled()
    assert not app.gui.act_export_all.isEnabled()
    # a second file is added to the first one
    app.gui.assign_filename(1)
    assert [m[0][0] for m in app.gui.camera_matrix] == [500, 500]
    assert not app.errors


def test_changing_the_method_deletes_results(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    app.calibrate()
    app.open_calibration()
    app.gui.how_to_calibrate.set("Load from file")
    app.gui.modify_play_popup()  # called by the option menu
    assert not np.any(app.gui.camera_matrix)
    assert not app.gui.act_export.isEnabled()


# invalid input and errors


@pytest.mark.parametrize("variable, label", [("c_k", 0), ("c_r", 1)])
def test_empty_calibration_parameter(app, examples, variable, label):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    getattr(app.gui, variable).set("")
    button.click()
    assert "can not be empty" in app.gui.label_msg[label].text()
    assert button.isEnabled()


@pytest.mark.parametrize("variable, label", [("image_width", 3), ("image_height", 4)])
def test_empty_image_size(app, variable, label):
    app.gui.pattern_load.set("Text")
    app.gui.modify_add_session_popup()
    getattr(app.gui, variable).set("")
    app.update()
    assert "can not be empty" in app.gui.label_msg[label].text()
    assert not app.errors


def test_opencv_error_during_calibration(app, examples, monkeypatch):
    def fail(*args, **kwargs):
        raise cv2.error("test")

    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    with monkeypatch.context() as m:
        m.setattr(toolboxClass._Calibration, "run_clustering_calibration", fail)
        button.click()
    assert app.gui.label_msg[1].text() == "Calibration fails"
    assert button.isEnabled()
    assert not app.gui.act_export.isEnabled()
    # the next try works
    button.click()
    assert app.gui.label_msg[1].text() == ""
    assert app.gui.rms[0] > 0


@pytest.mark.parametrize("calibrated", [False, True])
def test_popup_closed_during_calibration(app, examples, monkeypatch, calibrated):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    if calibrated:
        app.calibrate()
    before = np.array(app.gui.camera_matrix)
    app.open_calibration()
    app.gui.c_k.set(5)
    app.gui.c_r.set(3)
    runs = []
    update = app.gui.update_popup

    def close_after_two_runs(*args, **kwargs):
        runs.append(1)
        if len(runs) == 3:
            app.popup.close()
        return update(*args, **kwargs)

    monkeypatch.setattr(app.gui, "update_popup", close_after_two_runs)
    app.gui.btn_calibrate.click()
    # the calibration was stopped and the previous results are kept
    assert len(runs) == 3
    assert np.array_equal(app.gui.camera_matrix, before)
    assert app.gui.act_export.isEnabled() == calibrated
    assert app.gui.act_run.isEnabled()
    assert not app.errors
    # the next try works
    monkeypatch.undo()
    app.calibrate()
    assert app.gui.rms[0] > 0


# moving a feature


@pytest.mark.parametrize("zoom", [0, 2])
def test_move_feature(app, examples, zoom):
    name = "chessboard_1280x720"
    app.start(name)
    app.add_files(*files(examples(name)[0], 0))
    app.gui.tabs.setCurrentIndex(1)
    app.gui.act_move_feature.trigger()
    app.update()
    panel = app.gui.list_panel[0][1]
    app.scroll(panel, 160, 120, zoom)
    # click on the position of the image point (400, 300) in the panel
    x, y = app.panel_position(400, 300)
    app.click_panel(panel, x, y)
    app.gui.popupmsg_changes()
    app.gui.change_position_feature()
    # one pixel of the panel corresponds to several pixels of the image
    assert np.allclose(app.gui.detected_features[0][0][0], [[400, 300]], atol=3)
    assert not app.errors


# start, tabs and zoom


@pytest.mark.parametrize("language, title", [("en", "Cancel"), ("de", "Abbrechen")])
def test_start_from_another_folder(make_app, monkeypatch, tmp_path, language, title):
    monkeypatch.chdir(tmp_path)
    app = make_app(language)
    assert app.gui._("Cancel") == title
    assert not app.gui.act_new.icon().isNull()


def test_original_tab_after_text_session(app):
    app.gui.pattern_load.set("Text")
    app.gui.modify_add_session_popup()
    app.gui.object_pattern = np.ones((4, 1, 3), np.float32)
    app.gui.add_session()
    assert not app.gui.tabs.isTabEnabled(0)
    # a session without images is closed without asking
    app.gui.act_new.trigger()
    assert app.gui.label_msg and app.popup.isVisible()
    app.start(MONO)
    assert app.gui.tabs.isTabEnabled(0)
    assert not app.errors


def test_scroll_to_zoom_limits(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    panel = app.gui.list_panel[0][0]

    def scroll(n):
        app.scroll(panel, 50, 50, n)
        return app.gui.zoomhandler, app.gui.imscale, app.gui.image_offset[0]

    maximum = scroll(10)
    assert maximum[0] == 10
    assert scroll(1) == maximum
    assert scroll(2) == maximum
    assert scroll(-1)[0] == 9
    assert scroll(-12)[0] == 0
    assert app.gui.imscale == pytest.approx(1)
    assert not app.errors


# size of the window


@pytest.mark.parametrize("name", ["chessboard_1280x720", "chessboard_600x600", STEREO])
def test_resize_window(app, examples, name):
    app.start(name)
    app.add_folders(*examples(name))
    app.calibrate()
    app.wait(0.3)

    def sizes():
        charts = [app.gui.bar[i][j] for i in range(2) for j in range(app.gui.n_cameras)]
        for j, camera in enumerate(ge.DATASETS[name].cameras):
            image = app.gui.img[j][0].deviceIndependentSize()
            panel = app.gui.list_panel[j][0]
            width, height = panel.width(), panel.height()
            # as large as possible with the proportions of the original image
            assert image.width() / image.height() == pytest.approx(
                camera.size[0] / camera.size[1], rel=0.02
            )
            assert image.width() == width or image.height() == height
            assert image.width() <= width and image.height() <= height
            # in the center
            x, y = panel.position
            assert abs(2 * x + image.width() - width) <= 1
            assert abs(2 * y + image.height() - height) <= 1
        # everything is inside of the window
        for widget in (*charts, app.gui.tabs, app.gui.frm_results):
            corner = widget.mapTo(app.root, widget.rect().bottomRight())
            assert app.root.rect().contains(corner)
        return app.gui.img[0][0].height(), charts[0].width(), charts[0].height()

    # smaller than the minimum size
    app.resize(200, 200)
    minimum = app.root.minimumSize()
    assert app.root.size() == minimum
    small = sizes()
    app.resize(minimum.width() + 700, minimum.height() + 400)
    large = sizes()
    assert all(np.array(large) > small)
    app.resize(200, 200)
    assert sizes() == small
    assert not app.errors


def grayscale(pixmap):
    image = pixmap.toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    pixels = np.frombuffer(image.constBits(), np.uint8)
    return pixels.reshape(image.height(), image.bytesPerLine())[:, : image.width()].astype(float)


@pytest.mark.parametrize("position", [(0, 0), (150, 100), (500, 200)])
def test_zoomed_image(app, examples, position):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    app.wait(0.3)
    panel = app.gui.list_panel[0][0]
    ratio = panel.devicePixelRatioF()
    original = Image.fromarray(app.gui.img_original[0][0])
    for step in range(10):
        app.scroll(panel, *position)
        # also visible after zooming to a point next to the image
        assert app.gui.img[0][0]
        shown = grayscale(app.gui.img[0][0])
        # not larger than the panel
        assert shown.shape[1] <= panel.width() * ratio
        assert shown.shape[0] <= panel.height() * ratio
        if step not in (0, 4):
            continue
        # the same as the visible part of the complete enlarged image
        w, h = [round(s * app.gui.imscale * ratio) for s in app.gui.image_size(0)]
        x0, y0 = app.gui.image_offset[0]
        x, y = panel.position
        left, top = [max(round((a - b) * ratio), 0) for a, b in ((x, x0), (y, y0))]
        complete = np.asarray(original.resize((w, h)), float)
        expected = complete[top : top + shown.shape[0], left : left + shown.shape[1]]
        shown = shown[: expected.shape[0], : expected.shape[1]]
        # the positions differ by less than one pixel
        blur = [cv2.GaussianBlur(a, (0, 0), 3) for a in (shown, expected)]
        assert np.abs(blur[0] - blur[1]).max() < 40
    assert not app.errors


def test_resize_keeps_zoom(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    app.wait(0.3)
    panel = app.gui.list_panel[0][0]
    app.scroll(panel, 150, 60, 3)

    def center():
        return app.gui.panel_to_image(0, panel.width() / 2, panel.height() / 2)

    before, imscale, width = center(), app.gui.imscale, app.gui.image_size(0)[0]
    app.resize(1300, 1000)
    assert app.gui.image_size(0)[0] > width
    assert (app.gui.zoomhandler, app.gui.imscale) == (3, imscale)
    assert np.allclose(center(), before, atol=2)
    assert not app.errors


def test_resize_without_images(app):
    app.resize(1200, 900)
    app.start(STEREO)
    app.resize(1500, 950)
    app.gui.del_all()
    app.resize(1000, 700)
    assert not app.gui.list_panel[1][0].isVisible()
    assert not app.errors


# calculated parameters


@pytest.mark.parametrize("value, text", [(9e-5, "0.00009"), (-0.0203, "-0.02030"), (0, "-")])
def test_set_number(value, text):
    variable = Variable()
    set_number(variable, value)
    assert variable.get() == text


def test_layout_of_parameters(app, examples):
    app.start(STEREO)
    results = app.gui.frm_results
    width = results.minimumWidth()
    app.add_folders(*examples(STEREO))
    assert app.gui.n_total.get() == ge.N_IMAGES
    app.calibrate(k=3, r=5)
    app.update()
    # without the explanation of fixed values
    labels = [w for w in results.findChildren(QLabel) if not w.isHidden()]
    numbers = [w for w in labels if isinstance(w, VariableLabel)]
    # the size does not change when the results are shown
    results.adjust_width()
    assert results.minimumWidth() == width
    # everything is shown, right aligned in its column
    assert "-" not in [w.text() for w in numbers]
    assert all(w.alignment() & Qt.AlignmentFlag.AlignRight for w in numbers)
    assert all(w.width() >= w.sizeHint().width() for w in labels)
    for w in labels:
        assert w.mapTo(results, w.rect().topRight()).x() < results.viewport().width()
    assert not any(w.font().bold() for w in numbers)
    for title in ("Camera 1", "Camera 2", "Euler angles (\u00b0)", "Rotation matrix"):
        assert next(w for w in labels if w.text() == title).font().bold()
    assert re.fullmatch(r"\d+\.\d{3}", app.gui.fx[0].get())
    assert re.fullmatch(r"-?\d+\.\d{3}", app.gui.T_text[0].get())
    assert re.fullmatch(r"-?\d\.\d{5}", app.gui.R_text[0][1].get())
    assert not app.errors


def test_parameters_of_one_camera(app, examples):
    app.start(STEREO)
    app.wait(0.1)
    width = app.gui.frm_results.width()
    app.gui.act_close.trigger()
    app.gui.act_new.trigger()
    app.start(MONO)
    texts = [w.text() for w in app.gui.frm_results.findChildren(QLabel) if w.isVisible()]
    assert "Camera 1" in texts and "Camera 2" not in texts
    assert texts.count("Mean") == 1 and "Rotation matrix" not in texts
    # the space is used by the images
    assert app.gui.frm_results.width() < width - 50
    assert not app.errors


def rotation(x, y, z):
    """Rotate first around the fixed x axis, then y, then z."""
    rx, ry, rz = [cv2.Rodrigues(np.radians(a) * e)[0] for a, e in zip((x, y, z), np.eye(3))]
    return rz @ ry @ rx


@pytest.mark.parametrize(
    "angles", [(0, 0, 0), (10, 0, 0), (0, -20, 0), (0, 0, 30), (12, -34, 56), (-170, 80, 179)]
)
def test_rotation_to_euler(angles):
    assert np.allclose(rotation_to_euler(rotation(*angles)), angles)


@pytest.mark.parametrize("y", [90, -90])
def test_rotation_to_euler_gimbal_lock(y):
    R = rotation(20, y, 35)
    angles = rotation_to_euler(R)
    # other angles for the same rotation
    assert angles[2] == 0
    assert np.allclose(rotation(*angles), R)


def test_camera_distance(app, examples):
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    assert app.gui.distance_text.get() == "-"
    app.calibrate()
    vector = [float(v.get()) for v in app.gui.T_text]
    distance = float(app.gui.distance_text.get())
    assert distance == pytest.approx(np.linalg.norm(vector), abs=0.002)
    # the distance used to create the images
    d = ge.DATASETS[STEREO]
    r, t = ge.poses(STEREO, "perfect")[0]
    (r1, t1), (r2, t2) = [ge.camera_pose(d, r, t, j) for j in range(2)]
    R1, R2 = [m if np.shape(m) == (3, 3) else cv2.Rodrigues(np.asarray(m))[0] for m in (r1, r2)]
    centers = [-R.T @ np.ravel(t) for R, t in ((R1, t1), (R2, t2))]
    assert distance == pytest.approx(np.linalg.norm(centers[0] - centers[1]), rel=0.02)
    app.gui.del_all()
    assert app.gui.distance_text.get() == "-"
    assert not app.errors


def test_euler_angles(app, examples):
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    assert [v.get() for v in app.gui.euler_text] == ["-"] * 3
    app.calibrate()
    angles = [float(v.get()) for v in app.gui.euler_text]
    assert np.allclose(rotation(*angles), app.gui.R_stereo, atol=1e-4)
    # parallel cameras have valid angles and elements which are zero
    app.gui.R_stereo = np.eye(3)
    app.gui.updateCameraParametersGUI()
    assert [v.get() for v in app.gui.euler_text] == ["0.000"] * 3
    assert app.gui.R_text[0][1].get() == "0.00000"
    assert not app.errors


# views and areas


def test_select_view(app, examples):
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    for i, action in enumerate(app.gui.act_views):
        action.trigger()
        app.update()
        # the same view for both cameras
        for panels in app.gui.list_panel:
            assert [p.isVisible() for p in panels] == [i == k for k in range(5)]
        assert app.gui.scene.isVisible() == (i == 5)
    app.gui.tabs.setCurrentIndex(1)
    assert [a.isChecked() for a in app.gui.act_views] == [False, True, False, False, False, False]
    # not available with one camera
    app.gui.tabs.setCurrentIndex(4)
    app.gui.del_all()
    app.gui.act_new.trigger()
    app.start(MONO)
    assert not app.gui.act_views[4].isEnabled() and not app.gui.tabs.isTabEnabled(4)
    assert app.gui.act_views[app.gui.tabs.currentIndex()].isChecked()
    assert app.gui.tabs.currentIndex() != 4
    assert not app.errors


# 3D view


def scene_texts(app):
    return [t.get_text() for t in app.gui.scene.axes.texts]


def true_targets(name):
    """Return the points of all targets in m, in the coordinates of the first camera."""
    d = ge.DATASETS[name]
    points = ge.feature_points(d)
    points = np.column_stack([points, np.zeros(len(points))])
    targets = []
    for r, t in ge.poses(name, "perfect"):
        r, t = ge.camera_pose(d, r, t, 0)
        r = np.asarray(r, float)
        R = r if r.shape == (3, 3) else cv2.Rodrigues(r)[0]
        targets.append(points @ R.T + np.ravel(t))
    return np.array(targets) / 1000


@pytest.mark.parametrize("name", [MONO, STEREO])
def test_3d_view(app, examples, name):
    gui = app.gui
    app.start(name)
    gui.act_views[5].trigger()
    assert "Calibrate" in gui.scene.label.text()
    app.add_folders(*examples(name))
    app.calibrate()
    app.update()
    texts = scene_texts(app)
    assert ("Camera 1" in texts, "Camera 2" in texts) == (True, name == STEREO)
    assert {str(i + 1) for i in range(ge.N_IMAGES)} <= set(texts)
    # the targets are at the positions used to create the images
    true = true_targets(name)
    centers = np.array(gui.scene.centers)
    middle = (true.min(axis=1) + true.max(axis=1)) / 2
    assert np.allclose(centers[:, 1], middle[:, 2], rtol=0.05)
    assert np.allclose(centers[:, 0], middle[:, 0], atol=0.05)
    assert np.allclose(centers[:, 2], -middle[:, 1], atol=0.05)
    # another image
    app.click(2)
    shown = re.match(r"img_02\.png: distance ([\d.]+) m", gui.scene.label.text())
    assert shown and float(shown[1]) == pytest.approx(true[2, :, 2].mean(), rel=0.02)
    assert ("mean difference" in gui.scene.label.text()) == (name == STEREO)
    # markers up to the selected distance
    gui.scene_range.set("5 m")
    markers = [t for t in scene_texts(app) if t.endswith(" m")]
    assert markers == ["0.5 m", "1 m", "2 m", "3 m", "5 m"]
    n_lines = len(gui.scene.axes.lines)
    gui.scene_markers.set(False)
    assert len(gui.scene.axes.lines) < n_lines
    # back to the images, also after changing the size of the window
    app.resize(1300, 950)
    gui.act_views[0].trigger()
    app.wait(0.2)
    assert gui.img[0][0].width() > 0
    gui.act_views[5].trigger()
    gui.del_all()
    assert "Calibrate" in gui.scene.label.text() and not scene_texts(app)
    assert not app.errors


def test_3d_view_shows_wrong_extrinsics(app, examples):
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    app.calibrate()
    app.gui.act_views[5].trigger()

    def difference():
        return float(re.findall(r"([\d.]+) mm", app.gui.scene.label.text())[-1])

    assert difference() < 2
    app.gui.T_stereo = app.gui.T_stereo + np.array([[30], [0], [0]])
    app.gui.updateCameraParametersGUI()
    assert difference() == pytest.approx(30, abs=2)
    assert not app.errors


def test_3d_view_mouse(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    app.calibrate()
    app.gui.act_views[5].trigger()
    app.update()
    scene = app.gui.scene
    scene.canvas.draw()
    # a target which is not covered by another one
    positions = scene.screen_positions()
    gaps = [np.sort(np.hypot(*(positions - p).T))[1] for p in positions]
    index = int(np.argmax(gaps))
    ratio = scene.canvas.devicePixelRatioF()
    x, y = positions[index] / ratio
    y = scene.canvas.height() - y
    app.gui.index.set((index + 1) % 5)
    app.click_panel(scene.canvas, round(x), round(y))
    assert app.gui.index.get() == index
    assert app.gui.listbox.selected_rows() == [index]
    # zoom and rotation are kept when another target is selected
    zoom = scene.zoom
    app.scroll(scene.canvas, 50, 50, 2)
    assert scene.zoom > zoom
    zoom = scene.zoom
    scene.axes.view_init(10, 20)
    app.click((index + 1) % 5)
    assert scene.zoom == zoom and (scene.axes.elev, scene.axes.azim) == (10, 20)
    for button in scene.findChildren(QPushButton):
        button.click()
    assert scene.zoom < zoom and (scene.axes.elev, scene.axes.azim) == (0, -90)
    assert not app.errors


def test_height_of_images_and_charts(app):
    app.close_popup()
    splitter = app.gui.areas.widget(1)

    def proportion():
        upper, lower = splitter.sizes()
        return upper / (upper + lower)

    # also after the window was small
    app.resize(200, 200)
    app.resize(1200, 1400)
    assert proportion() == pytest.approx(0.6, abs=0.02)
    # the user moves the border
    splitter.moveSplitter(round(splitter.height() * 0.4), 1)
    assert proportion() == pytest.approx(0.4, abs=0.02)
    app.resize(1200, 1600)
    assert proportion() == pytest.approx(0.4, abs=0.02)
    assert not app.errors


def test_hide_areas(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    app.resize(1300, 900)
    gui = app.gui
    for action, area in (
        (gui.act_show_browser, gui.frm_browser),
        (gui.act_show_results, gui.frm_results),
        (gui.act_show_charts, gui.frm_charts),
    ):
        size = gui.panel_size[0]
        action.trigger()
        assert not area.isVisible()
        # the image uses the space
        app.wait_until(lambda: sum(gui.panel_size[0]) > sum(size))
        action.trigger()
        assert area.isVisible()
        app.wait_until(lambda: gui.panel_size[0] == size)
    assert not app.errors


# tooltips, deprecated functions and language


def show_hint(widget, x=2, y=2):
    """Request the tooltip like a mouse waiting over the widget."""
    position = QPoint(x, y)
    event = QHelpEvent(QEvent.Type.ToolTip, position, widget.mapToGlobal(position))
    QApplication.sendEvent(widget, event)
    return QToolTip.text()


def test_hints_of_frames(app):
    app.close_popup()
    frame = app.gui.frm_intrinsics
    assert "of the intrinsics" in show_hint(frame)
    # the widgets inside of the frame show the same hint
    for label in frame.findChildren(QLabel):
        QToolTip.hideText()
        assert show_hint(label) == frame.toolTip()
    assert "image list" in show_hint(app.gui.listbox.viewport())
    assert show_hint(app.gui.bar[0][0]) != show_hint(app.gui.bar[1][0]) != ""
    assert not app.errors


def all_actions(app, menu=None):
    """Return the actions of all menus and their submenus, without separators."""
    actions = []
    for menu in app.gui.menus if menu is None else [menu]:
        for action in menu.actions():
            if action.menu():
                actions += all_actions(app, action.menu())
            elif not action.isSeparator():
                actions.append(action)
    return actions


@pytest.mark.parametrize("language", ["en", "de"])
def test_all_toolbar_widgets_have_hints(make_app, examples, language):
    app = make_app(language)
    app.start(MONO)
    app.add_files(files(examples(MONO)[0], 0)[0])
    # also shows the widgets to select and change a feature
    app.gui.act_move_feature.trigger()
    app.update()
    gui = app.gui
    buttons = [gui.toolbar.widgetForAction(a) for a in gui.toolbar.actions() if a.text()]
    widgets = [b for b in buttons if b] + [gui.select_feature, gui.btn_change_feature]
    # also when they are disabled
    assert not gui.act_export.isEnabled()
    messages = {show_hint(w) for w in widgets}
    assert "" not in messages and len(messages) == len(widgets) == 11
    # the menus show the hints in the status bar
    hints = [a.statusTip() for a in all_actions(app)]
    assert "" not in hints and len(set(hints)) == len(hints)
    assert not app.errors


def test_no_deprecated_functions(make_app, examples):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        # old versions of matplotlib set it for the first chart of a process
        warnings.filterwarnings("ignore", ".*AA_UseHighDpiPixmaps", DeprecationWarning)
        app = make_app()
        app.start(MONO)
        app.add_files(*files(examples(MONO)[0], *range(3)))
        app.calibrate()
    assert app.gui.rms[0] > 0
    assert not app.errors


def test_german_texts(make_app, examples):
    app = make_app("de")
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    app.calibrate()
    assert app.gui.btn_change_feature.text() == "Aendern"
    assert app.gui.ax[0][0].get_ylabel() == "Pixel"
    app.gui.how_to_calibrate.set("Laden aus Datei")
    app.open_calibration()
    texts = [b.text() for b in app.gui.frm_load.findChildren(QPushButton)]
    assert texts == ["Int. Parameter Kamera 1", "Int. Parameter Kamera 2", "Ext. Parameter"]
    assert not app.errors


# locating an image by a click on its target


def test_locate_image_of_second_camera(app, examples):
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    d = ge.DATASETS[STEREO]
    h, n = d.height, d.width * d.height

    def first_image(camera, x, y):
        for i, f in enumerate(app.gui.detected_features[camera]):
            corners = np.array(
                [app.panel_position(*p[0], camera) for p in f[[0, h - 1, n - 1, n - h]]], np.float32
            )
            distance = cv2.pointPolygonTest(corners, (x, y), True)
            if distance > 1:
                return i
            if distance > -1:
                return "border"
        return None

    points = [
        (x, y, first_image(0, x, y), first_image(1, x, y))
        for x in range(5, app.gui.panel_size[1][0], 5)
        for y in range(5, app.gui.panel_size[1][1], 5)
    ]
    points = [p for p in points if isinstance(p[3], int)]
    # only visible for the second camera / another image for the first camera
    only_second = next(p for p in points if p[2] is None)
    different = next(p for p in points if isinstance(p[2], int) and p[2] != p[3])
    app.gui.act_locate.trigger()
    for x, y, _, expected in (only_second, different):
        app.click_panel(app.gui.list_panel[1][0], x, y)
        assert app.gui.index.get() == expected
        assert app.gui.listbox.selected_rows() == [expected]
    assert not app.errors


# selection in the image list


def test_click_and_shift_click(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    app.click(1)
    assert app.gui.listbox.selected_rows() == [1]
    app.click(3, SHIFT)
    assert app.gui.listbox.selected_rows() == [1, 2, 3]


def test_control_click(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    app.click(1)
    app.click(3, CONTROL)
    app.click(4, CONTROL)
    assert app.gui.listbox.selected_rows() == [1, 3, 4]
    app.click(3, CONTROL)
    assert app.gui.listbox.selected_rows() == [1, 4]
    app.gui.del_single()
    assert app.names() == ["img_00.png", "img_02.png", "img_03.png"]
    assert not app.errors


# scaling for screens with a high resolution


@pytest.mark.parametrize(
    "size, scaling",
    [
        ((1280, 1024), 1),
        ((1920, 1080), 1),
        ((2560, 1440), 4 / 3),
        ((3840, 2160), 2),
        ((3440, 1440), 4 / 3),
        ((6144, 3456), 3.2),
    ],
)
def test_automatic_scaling(size, scaling):
    assert automatic_scaling(*size) == pytest.approx(scaling)


def test_scaled_sizes(make_app):
    def sizes(scaling):
        app = make_app(scaling=scaling)
        # only one application can have an open popup
        app.close_popup()
        gui = app.gui
        return (
            [gui.toolbar.iconSize().width(), gui.list_panel[0][0].sizeHint().width()],
            gui.listbox.fontMetrics().height(),
            [gui.bar[0][0].sizeHint().width(), gui.bar[0][0].sizeHint().height()],
        )

    (images, text, chart), (images_2, text_2, chart_2) = sizes(1), sizes(2)
    assert np.allclose(np.divide(images_2, images), 2, atol=0.05)
    assert text_2 / text == pytest.approx(2, abs=0.25)
    # the charts depend on the screen size and are not scaled again
    assert np.allclose(chart_2, chart, rtol=0.02)


def test_click_in_scaled_image(make_app, examples):
    app = make_app(scaling=2)
    name = "chessboard_1280x720"
    app.start(name)
    app.add_files(*files(examples(name)[0], 0))
    # the window can be limited by a small screen
    app.resize(app.root.sizeHint().width(), app.root.sizeHint().height())
    app.gui.tabs.setCurrentIndex(1)
    app.gui.act_move_feature.trigger()
    app.update()
    assert app.gui.img[0][1].width() > 600
    x, y = app.panel_position(400, 300)
    app.click_panel(app.gui.list_panel[0][1], x, y)
    assert np.allclose(app.gui.new_coord_feature[0], [[400, 300]], atol=2)
    assert not app.errors


# input by the user


def test_typing_in_new_session(app):
    # width, height and distance, the enter key must not click a button
    width, height, distance = [
        e for e in app.popup.findChildren(QLineEdit) if e.isVisible() and not e.isReadOnly()
    ]
    for entry, keys, text in (
        (width, "a1-2.", "12"),
        (height, "7", "7"),
        (distance, "x2.5.", "2.5"),
    ):
        entry.selectAll()
        QTest.keyClicks(entry, keys)
        QTest.keyClick(entry, Qt.Key.Key_Return)
        assert entry.text() == text
    assert (app.gui.p_width, app.gui.p_height, app.gui.f_distance) == (12, 7, 2.5)
    width.selectAll()
    QTest.keyClick(width, Qt.Key.Key_Delete)
    assert app.gui.label_msg[0].text() == "width parameter can not be empty"
    app.gui.add_session()
    assert app.popup.isVisible()
    assert not app.errors


def test_warning_for_even_pattern(app):
    assert not app.gui.l_error.isVisible()
    app.gui.pattern_width.set(8)
    assert app.gui.l_error.isVisible()
    app.gui.pattern_width.set(9)
    assert not app.gui.l_error.isVisible()


def test_select_file_type(app):
    button = next(b for b in app.popup.findChildren(QRadioButton) if b.text() == "Images")
    for key, text in ((Qt.Key.Key_Right, True), (Qt.Key.Key_Left, False)):
        QTest.keyClick(app.popup.focusWidget() if not text else button, key)
        assert app.gui.frm_text.isVisible() == text
        assert app.gui.frm_image_size.isVisible() == text
        assert app.gui.frm_images.isVisible() != text
    assert not app.errors


def test_popup_closed_during_import(app, examples, monkeypatch):
    detect = toolboxClass._Load.detect_features
    calls = []

    def detect_and_close(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            app.popup.close()
        return detect(*args, **kwargs)

    monkeypatch.setattr(toolboxClass._Load, "detect_features", detect_and_close)
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(6)))
    # the same as cancelling the import, the loaded images can be used
    assert app.gui.n_total.get() == app.gui.listbox.count() == 3
    assert app.gui.act_run.isEnabled()
    assert not app.errors


def test_options_in_both_dialogs(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(6)))
    app.gui.act_options.trigger()
    # the last options fix k1, k2 and k3, followed by the fixed values
    app.popup.findChildren(QCheckBox)[6].click()
    app.close_popup()
    button = app.open_calibration()
    boxes = app.popup.findChildren(QCheckBox)
    assert [b.isChecked() for b in boxes] == [False] * 6 + [True] + [False] * 6
    boxes[3].click()
    assert app.gui.p_zero_tangent_distance.get()
    button.click()
    # p1, p2 and k3 are not calculated
    assert [app.gui.dist_coefs[0][i][0] == 0 for i in range(5)] == [False, False, True, True, True]
    assert not app.errors


# fixed intrinsic parameters


def write_intrinsics(path, camera, distortion=(0, 0, 0, 0, 0)):
    path.write_text(format_intrinsics(ge.camera_matrix(camera), np.reshape(distortion, (5, 1))))
    return path


def fixed_labels(app):
    """Return the texts of the results with the color of fixed values."""
    labels = app.gui.frm_results.findChildren(VariableLabel)
    return [w.text() for w in labels if fixed_color() in w.styleSheet()]


def test_only_extrinsics(app, examples, tmp_path):
    d = ge.DATASETS[STEREO]
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    button = app.open_calibration()
    for j in range(2):
        app.choose_files(write_intrinsics(tmp_path / ("%d.txt" % j), d.cameras[j]))
        [b for b in app.popup.findChildren(QPushButton) if b.text() == "Load file"][j].click()
        assert all(v.get() for v in app.gui.fix_group[j].values())
    app.gui.c_k.set(3)
    app.gui.c_r.set(6)
    button.click()
    app.close_popup()
    gui = app.gui
    for j in range(2):
        # exactly the values of the file, also for the smaller image
        assert np.allclose(gui.camera_matrix[j], ge.camera_matrix(d.cameras[j]), atol=1e-6)
        assert not np.any(gui.dist_coefs[j])
        assert gui.fx[j].get() == "%.3f" % d.cameras[j].fx
        assert gui.k1[j].get() == "0.00000"
        assert gui.sd_fx[j].get() == gui.sd_k5[j].get() == "fixed"
    assert np.allclose(gui.R_stereo, d.stereo.R, atol=0.005)
    assert np.allclose(gui.T_stereo, d.stereo.T, atol=1)
    # mean and deviation of nine parameters of both cameras, the extrinsics are calculated
    assert len(fixed_labels(app)) == 36
    assert not gui.frm_intrinsics.notes[0].isHidden()
    assert gui.frm_extrinsics.notes[0].isHidden()
    assert 0 < gui.rms[2] < 0.5
    # a new session has other cameras
    gui.act_close.trigger()
    app.popup.findChildren(QPushButton)[0].click()
    assert not any(v.get() for f in gui.fix_group for v in f.values())
    assert not fixed_labels(app)
    assert not app.errors


def test_fixed_values_of_one_camera(app, examples):
    d = ge.DATASETS[STEREO]
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    button = app.open_calibration()
    entry = next(
        e
        for e in app.popup.findChildren(QLineEdit)
        if getattr(e, "variable", None) is app.gui.fixed_values[1]["fx"]
    )
    assert not entry.isEnabled()
    boxes = app.popup.findChildren(QCheckBox)[7:]
    # focal length of the second camera
    boxes[6].click()
    assert entry.isEnabled()
    button.click()
    assert "Camera 2" in app.gui.label_fixed.text() and "fx" in app.gui.label_fixed.text()
    assert not np.any(app.gui.camera_matrix[0])
    QTest.keyClicks(entry, "350.5")
    app.gui.fixed_values[1]["fy"].set("351")
    button.click()
    assert not app.gui.label_fixed.text()
    app.close_popup()
    assert app.gui.camera_matrix[1][0][0] == 350.5 and app.gui.camera_matrix[1][1][1] == 351
    assert abs(app.gui.camera_matrix[0][0][0] / d.cameras[0].fx - 1) < 0.02
    assert np.allclose(app.gui.T_stereo, d.stereo.T, atol=5)
    assert fixed_labels(app) == ["350.500", "fixed", "351.000", "fixed"]
    # without fixed values nothing is marked
    app.gui.fix_group[1]["fx", "fy"].set(False)
    app.calibrate()
    assert not fixed_labels(app) and app.gui.frm_intrinsics.notes[0].isHidden()
    assert app.gui.sd_fx[1].get() != "fixed"
    assert not app.errors


def test_fixed_by_options(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(6)))
    app.gui.p_fix_k3.set(True)
    app.gui.p_zero_tangent_distance.set(True)
    app.calibrate()
    assert fixed_labels(app) == ["0.00000", "fixed"] * 3
    # the color depends on the theme
    before = fixed_color()
    apply_theme("dark")
    app.update()
    assert fixed_color() != before and len(fixed_labels(app)) == 6
    apply_theme("system")
    assert not app.errors


@pytest.mark.parametrize("name, value", [("cx", "700"), ("cy", ""), ("fx", "0"), ("k1", "-")])
def test_invalid_fixed_values(app, examples, name, value):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    for n, v in (("fx", 700), ("fy", 700), ("cx", 320), ("cy", 240)):
        app.gui.fixed_values[0][n].set(v)
    app.gui.fixed_values[0][name].set(value)
    for variable in app.gui.fix_group[0].values():
        variable.set(True)
    button.click()
    assert "value of %s is missing" % name in app.gui.label_fixed.text()
    assert not np.any(app.gui.camera_matrix[0])
    assert not app.errors


def test_invalid_file_for_fixed_values(app, examples, tmp_path):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    app.open_calibration()
    (tmp_path / "a.txt").write_text("nothing")
    app.choose_files(tmp_path / "a.txt")
    app.gui.load_fixed_values(0)
    assert "no intrinsic parameters" in app.gui.label_fixed.text()
    assert not any(v.get() for v in app.gui.fix_group[0].values())
    app.choose_files()
    app.gui.load_fixed_values(0)
    assert not app.errors


def test_loaded_parameters_are_marked(app, examples, tmp_path):
    d = ge.DATASETS[STEREO]
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    button = app.open_calibration()
    app.gui.how_to_calibrate.set("Load from file")
    app.gui.modify_play_popup()
    assert not app.gui.frm_fixed.isVisible()
    for j in range(2):
        app.choose_files(write_intrinsics(tmp_path / ("%d.txt" % j), d.cameras[j]))
        app.gui.assign_filename(j)
    button.click()
    # the missing extrinsics are calculated
    assert len(fixed_labels(app)) == 36
    path = tmp_path / "extrinsics.txt"
    path.write_text(format_extrinsics(d.stereo.R, d.stereo.T))
    app.choose_files(path)
    app.gui.assign_filename(2)
    button.click()
    assert len(fixed_labels(app)) == 36 + 9 + 3 + 3 + 1
    assert not app.errors


def test_only_one_tool_is_active(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    for tool in app.gui.tools:
        tool.trigger()
        app.update()
        assert [b for b in app.gui.tools if b.isChecked()] == [tool]
        assert app.gui.select_feature.isVisible() == (tool is app.gui.act_move_feature)
        assert app.gui.act_change_feature.isEnabled() == (tool is app.gui.act_move_feature)
    app.gui.tools[-1].trigger()
    assert not any(b.isChecked() for b in app.gui.tools)
    assert not app.errors


def test_zoom_buttons(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    panel = app.gui.list_panel[0][0]
    app.gui.act_zoom_more.trigger()
    app.click_panel(panel, 100, 100)
    app.click_panel(panel, 100, 100)
    assert app.gui.zoomhandler == 2
    app.gui.act_zoom_less.trigger()
    app.click_panel(panel, 100, 100)
    assert app.gui.zoomhandler == 1
    # small steps of a touchpad
    app.scroll(panel, 100, 100, 7, angle=30)
    assert app.gui.zoomhandler == 2
    # a click on the same image resets the zoom
    app.click(0)
    assert app.gui.zoomhandler == 0 and app.gui.imscale == 1
    assert not app.errors


def test_click_on_bar(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    app.calibrate()
    app.update()
    for chart, variable in ((0, app.gui.index), (1, app.gui.index_corner)):
        canvas = app.gui.bar[chart][0]
        rect = app.gui.dr[chart][0][2]
        x, y = rect.axes.transData.transform((2, rect.get_height() / 2))
        ratio = canvas.devicePixelRatioF()
        app.click_panel(canvas, round(x / ratio), round(canvas.height() - y / ratio))
        assert variable.get() == 2
    assert app.gui.listbox.selected_rows() == [2]
    assert not app.errors


def test_shortcuts(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    app.root.activateWindow()
    # shortcuts only work in the active window
    app.wait_until(app.root.isActiveWindow)
    QTest.keyClick(app.gui.listbox, Qt.Key.Key_Down)
    assert app.gui.index.get() == 1
    QTest.keyClick(app.root, Qt.Key.Key_Delete)
    assert app.names() == ["img_00.png", "img_02.png", "img_03.png"]
    QTest.keyClick(app.root, Qt.Key.Key_F5)
    assert app.popup.isVisible() and app.gui.btn_calibrate.isVisible()
    assert not app.errors


def click_button(app, text):
    next(b for b in app.popup.findChildren(QPushButton) if b.text() == text).click()
    app.update()


def test_close_session(app, examples):
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    app.calibrate()
    app.gui.act_move_feature.trigger()
    app.gui.act_close.trigger()
    click_button(app, "Cancel")
    assert app.gui.listbox.count() == ge.N_IMAGES
    app.gui.act_close.trigger()
    click_button(app, "Yes")
    assert app.gui.listbox.count() == 0
    # no old images and results are shown
    assert all(panel.pixmap is None for panels in app.gui.list_panel for panel in panels)
    assert app.gui.fx[0].get() == "-"
    assert not app.gui.act_run.isEnabled()
    assert not app.gui.act_move_feature.isChecked()
    assert not app.gui.select_feature.isVisible()
    assert app.gui.label_session.text() == "No session"
    # a new session can be started
    app.gui.act_new.trigger()
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(3)))
    app.calibrate()
    assert app.gui.rms[0] > 0
    assert not app.errors


def test_new_session_replaces_active_one(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0, 1))
    app.gui.act_new.trigger()
    click_button(app, "Cancel")
    assert app.gui.n_total.get() == 2
    app.gui.act_new.trigger()
    click_button(app, "Yes")
    assert app.popup.isVisible() and app.gui.c_pattern.isVisible()
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    assert app.gui.n_total.get() == ge.N_IMAGES
    assert not app.errors


# menus, status bar and settings


def test_enabled_actions(app, examples):
    gui = app.gui
    always = {gui.act_new, gui.act_settings, gui.act_quit, gui.act_manual, gui.act_about}
    always |= {gui.act_show_browser, gui.act_show_results, gui.act_show_charts, *gui.act_views}
    always |= set(gui.act_themes.values())

    def enabled():
        return {a for a in all_actions(app) if a.isEnabled()} - always

    app.close_popup()
    assert always <= set(all_actions(app)) and enabled() == set()
    app.start(MONO)
    session = {gui.act_add_file, gui.act_add_folder, gui.act_export_features}
    session |= {gui.act_close, gui.act_target, gui.act_options}
    assert enabled() >= session and not gui.act_run.isEnabled()
    app.add_files(*files(examples(MONO)[0], *range(4)))
    assert set(all_actions(app)) - enabled() - always == {
        gui.act_change_feature,
        gui.act_export,
        gui.act_export_all,
        gui.act_export_report,
    }
    app.calibrate()
    assert gui.act_export.isEnabled() and gui.act_export_all.isEnabled()
    gui.listbox.selectAll()
    gui.act_remove.trigger()
    assert not gui.act_run.isEnabled() and not gui.act_remove.isEnabled()
    gui.del_all()
    assert enabled() == set()
    gui.act_new.trigger()
    app.start(STEREO)
    # the images of two cameras are only added by folders
    assert not gui.act_add_file.isEnabled() and gui.act_add_folder.isEnabled()
    assert not app.errors


@pytest.mark.parametrize("language", ["en", "de"])
def test_menus(make_app, language):
    app = make_app(language)
    titles = [m.title() for m in app.gui.menus]
    assert titles[0] == ("&File" if language == "en" else "&Datei")
    # each letter and each shortcut is only used once
    assert len({t[t.index("&") + 1] for t in titles}) == len(titles) == 5
    shortcuts = [s.toString() for a in all_actions(app) for s in a.shortcuts()]
    assert len(set(shortcuts)) == len(shortcuts)
    assert {"Ctrl+N", "Ctrl+Q", "F5", "Del"} <= set(shortcuts)
    # all actions of the toolbar are also in the menus
    toolbar = {a for a in app.gui.toolbar.actions() if a.text()}
    assert toolbar <= set(all_actions(app))


def test_status_bar(app, examples):
    status = app.gui.label_session
    assert status.text() == "No session"
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    d = ge.DATASETS[STEREO]
    text = "Stereo  \u00b7  Chessboard %dx%d, %g mm" % (d.width, d.height, d.distance)
    text += "  \u00b7  %d image pairs" % ge.N_IMAGES
    assert status.text() == text
    app.calibrate()
    text += "  \u00b7  RMS %.3f px" % app.gui.rms[2]
    assert status.text() == text
    app.gui.act_remove.trigger()
    assert status.text().endswith("(Not Updated)")
    assert "%d image pairs" % (ge.N_IMAGES - 1) in status.text()


def test_reset_zoom(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    offset = app.gui.image_offset[0]
    app.scroll(app.gui.list_panel[0][0], 50, 50, 3)
    assert app.gui.image_offset[0] != offset
    app.gui.act_zoom_reset.trigger()
    assert app.gui.imscale == 1 and app.gui.image_offset[0] == offset
    assert not app.errors


def test_settings(make_app):
    app = make_app(None, None)
    assert app.gui.language == "en"
    app.gui.act_settings.trigger()
    assert app.gui.setting_scaling.get() == "Automatic"
    app.gui.setting_language.set("Deutsch")
    app.gui.setting_scaling.set("150 %")
    click_button(app, "Cancel")
    assert load_settings() == (None, None)
    app.gui.act_settings.trigger()
    app.gui.setting_language.set("Deutsch")
    app.gui.setting_scaling.set("150 %")
    click_button(app, "Save")
    assert load_settings() == ("de", 1.5)
    # used after the next start
    app = make_app(None, None)
    assert (app.gui.language, app.gui.scaling) == ("de", 1.5)
    app.gui.act_settings.trigger()
    app.gui.setting_scaling.set("Automatisch")
    click_button(app, "Speichern")
    assert load_settings() == ("de", None)
    # arguments of the program are preferred
    assert make_app("en", 1).gui.language == "en"
    assert not app.errors


def icon_contrast(action, mode):
    """Return the largest difference between the icon and the background."""
    image = QImage(32, 32, QImage.Format.Format_RGB32)
    image.fill(background_color())
    painter = QPainter(image)
    action.icon().paint(painter, 0, 0, 32, 32, Qt.AlignmentFlag.AlignCenter, mode)
    painter.end()
    lightness = grayscale(QPixmap.fromImage(image))
    return np.abs(lightness - lightness[0, 0]).max()


@pytest.mark.parametrize("language", ["en", "de"])
def test_themes(make_app, examples, language):
    app = make_app(language)
    gui = app.gui
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    app.calibrate()
    assert gui.act_themes["system"].isChecked()
    before = background_color()
    for theme in ("dark", "light", "dark"):
        gui.act_themes[theme].trigger()
        app.wait(0.1)
        assert is_dark() == (theme == "dark")
        assert load_theme() == theme
        for action in gui.icons:
            # also visible when the action is disabled
            assert icon_contrast(action, QIcon.Mode.Normal) > 150
            assert 60 < icon_contrast(action, QIcon.Mode.Disabled) < 150
        background = gui.f[0][0].get_facecolor()
        assert (sum(background[:3]) < 1.5) == (theme == "dark")
        # the results are still shown
        assert len(gui.dr[0][0]) == ge.N_IMAGES
        assert "mean" in gui.ax[0][0].get_title() or language == "de"
    # used after the next start
    app = make_app(language)
    assert is_dark() and app.gui.act_themes["dark"].isChecked()
    app.gui.act_themes["system"].trigger()
    app.wait(0.1)
    assert background_color() == before
    assert not app.errors


def test_invalid_settings():
    settings = open_settings()
    settings.setValue("language", "xx")
    settings.setValue("scaling", "large")
    settings.sync()
    assert load_settings() == (None, None)


def test_help(app, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: [opened.append(url)])
    app.close_popup()
    app.gui.act_manual.trigger()
    assert os.path.isfile(opened[0].toLocalFile()) and not app.popup.isVisible()
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: False)
    app.gui.act_manual.trigger()
    assert any("can not be opened" in t for t in popup_texts(app))
    app.gui.act_about.trigger()
    assert any(cv2.__version__ in t for t in popup_texts(app))
    assert any("Toolbox %s<" % __version__ in t for t in popup_texts(app))
    assert not app.errors


def test_export_parameters(app, examples, tmp_path):
    app.start(STEREO)
    app.add_folders(*examples(STEREO))
    app.calibrate()
    names = []

    def save():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QFileDialog)
        names.append(os.path.basename(dialog.selectedFiles()[0]))
        # without extension, it is added by the dialog
        entry = dialog.findChild(QLineEdit)
        assert entry is not None
        entry.setText(str(tmp_path / ("file_%d" % len(names))))
        if len(names) < 3:
            QTimer.singleShot(100, save)
        dialog.accept()

    QTimer.singleShot(100, save)
    app.gui.act_export.trigger()
    assert not app.errors
    assert [os.path.splitext(n)[0] for n in names] == [
        "intrinsics_first_camera",
        "intrinsics_second_camera",
        "extrinsics",
    ]
    matrix, _ = toolboxClass._Load.parse_intrinsics((tmp_path / "file_2.txt").read_text())
    assert np.allclose(matrix, app.gui.camera_matrix[1])
    R, T = toolboxClass._Load.parse_extrinsics((tmp_path / "file_3.txt").read_text())
    assert np.allclose(R, app.gui.R_stereo) and np.allclose(T, app.gui.T_stereo)


def test_export_cancelled(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(3)))
    app.calibrate()
    QTimer.singleShot(100, lambda: QApplication.activeModalWidget().reject())
    app.gui.act_export.trigger()
    assert not app.errors


def test_opencv_qt_paths_are_removed():
    # they are set by importing cv2 and would prevent the start on Linux
    for name in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        assert "cv2" not in os.environ.get(name, "")


@pytest.mark.parametrize("language", ["en", "de"])
def test_dialog_titles(make_app, language):
    """The dialogs are named like the entries of the menus."""
    app = make_app(language)
    gui = app.gui

    def title():
        app.update()
        text = app.popup.windowTitle()
        app.close_popup()
        return text

    def name(action):
        return action.text().rstrip(".")

    gui.act_new.trigger()
    assert title() == name(gui.act_new)
    app.start()
    gui.act_target.trigger()
    assert title() == gui._("Target")
    gui.act_options.trigger()
    assert title() == gui._("Calibration Options")
    gui.play_popup()
    assert title() == gui._("Run Calibration")
    gui.popupmsg()
    assert title() == gui._("Import Files")
    gui.popupmsg_changes()
    assert title() == name(gui.act_change_feature)
    gui.popupmsg_closing(lambda: None)
    assert title() == name(gui.act_close)
    gui.report_popup("report.pdf")
    assert title() == name(gui.act_export_report)


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize("text", [False, True])
def test_titles_of_file_dialogs(make_app, monkeypatch, language, text):
    """The dialogs ask for the type of files used by the session."""
    app = make_app(language)
    gui = app.gui
    app.start()
    titles = []

    def ask(parent, title, *args):
        titles.append(title)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", ask)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: ask(*args)[0])
    gui.pattern_load.set(gui._("Text") if text else gui._("Images"))
    gui.act_add_file.trigger()
    gui.act_add_folder.trigger()
    if text:
        assert titles == [
            gui._("Please select text files with 2D points"),
            gui._("Please select the folder with the 2D points of camera %d") % 1,
        ]
    else:
        assert titles == [
            gui._("Please select images"),
            gui._("Please select the folder with the images of camera %d") % 1,
        ]
    assert not app.errors


def test_names_of_distortion_coefficients(app):
    """The results use the names of OpenCV."""
    app.close_popup()
    texts = [label.text() for label in app.gui.frm_intrinsics.findChildren(QLabel)]
    start = texts.index("k1")
    names = [t for t in texts[start:] if t in ("k1", "k2", "p1", "p2", "k3", "k4", "k5")]
    assert names == ["k1", "k2", "p1", "p2", "k3"]


@pytest.mark.parametrize("original", [None, "/opt/lib"])
def test_library_path_of_other_programs(monkeypatch, original):
    # set by the executable for Linux, see toolbox.spec
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/tmp/_MEI123")
    if original is None:
        monkeypatch.delenv("LD_LIBRARY_PATH_ORIG", raising=False)
    else:
        monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", original)
    # nothing to do when running from source
    restore_library_path()
    assert os.environ["LD_LIBRARY_PATH"] == "/tmp/_MEI123"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    restore_library_path()
    assert os.environ.get("LD_LIBRARY_PATH") == original
