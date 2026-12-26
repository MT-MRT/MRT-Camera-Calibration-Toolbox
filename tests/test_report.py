"""Tests of the calibration report."""

import io
import os

import cv2
import generate_examples as ge
import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QLineEdit, QPushButton

from toolboxClass.export_functions import format_extrinsics, format_intrinsics
from toolboxClass.miscTools.report_page import BOTTOM, HEIGHT, Document, shorten, text_width, wrap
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

MONO = "chessboard_640x480"
STEREO = "stereo_640x480_320x240"
STEREO_PARTIAL = "stereo_radon_partial"
K = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1]], float)


# calculations


def test_field_of_view():
    assert field_of_view(K, (480, 640)) == pytest.approx(
        [2 * np.degrees(np.arctan(320 / 700)), 2 * np.degrees(np.arctan(240 / 700))]
    )


def test_distortion_map():
    x, y, displacement = distortion_map(K, np.zeros((5, 1)), (480, 640))
    assert (x[-1], y[-1]) == (639, 479) and np.allclose(displacement, 0, atol=1e-6)
    d = np.array([[-0.1], [0], [0], [0], [0]])
    x, y, displacement = distortion_map(K, d, (480, 640))
    # project a point to the corner of the image
    corner = cv2.undistortPoints(np.array([[[639.0, 479.0]]]), K, d).ravel()
    distorted = cv2.projectPoints(np.array([[*corner, 1.0]]), np.zeros(3), np.zeros(3), K, d)[0]
    assert np.allclose(distorted, (639, 479), atol=0.01)
    ideal = K[:2, :2] @ corner + K[:2, 2]
    assert displacement[-1, -1] == pytest.approx(np.hypot(*(ideal - (639, 479))), rel=1e-3)
    assert displacement[-1, -1] > 5 and displacement.argmax() == 0


def test_image_coverage():
    grid = np.array([[[x + 5.0, y + 5.0]] for x in range(0, 50, 10) for y in range(0, 100, 10)])
    assert image_coverage([grid], (100, 100)) == pytest.approx(0.5)
    # hidden features do not count
    grid[::2] = np.nan
    assert image_coverage([grid, grid], (100, 100)) == pytest.approx(0.25)


def test_target_tilts():
    points = np.array([[x, y, 0] for x in range(4) for y in range(3)], float)
    targets = []
    for angle in (0, 20, -35):
        R = cv2.Rodrigues(np.radians([0.0, angle, 0]))[0]
        targets.append(points @ R.T + (1, 2, 30))
    assert np.allclose(target_tilts(targets), [0, 20, 35], atol=1e-4)


def test_errors_of_visible_features():
    features = [np.zeros((4, 1, 2)), np.zeros((4, 1, 2))]
    features[0][1] = np.nan
    projections = [np.full((4, 1, 2), (3.0, 4.0)), np.zeros((4, 1, 2))]
    positions, differences = visible_differences(features, projections)
    assert len(positions) == len(differences) == 7
    assert np.allclose(differences[:3], (-3, -4)) and np.allclose(differences[3:], 0)
    assert np.allclose(rms_of_images(features, projections), [5, 0])
    assert noticeable_images([0.1, 0.12, 0.09, 0.3]) == [3]


def test_mean_differences():
    positions = np.array([[5, 5], [6, 6], [115, 5]], float)
    differences = np.array([[1, 0], [3, 0], [0, -2]], float)
    centers, means = mean_differences(positions, differences, (60, 120))
    assert np.allclose(centers, [[5, 5], [115, 5]]) and np.allclose(means, [[2, 0], [0, -2]])


# pages


def test_texts_fit_into_their_space():
    name = "a_very_long_name_of_an_image_" * 4 + "0815.png"
    short = shorten(name, 100)
    assert text_width(short) <= 100 and short[:2] == "a_" and short.endswith(".png")
    assert shorten("img.png", 100) == "img.png"
    lines = wrap("several words " * 20, 150)
    assert " ".join(lines) == ("several words " * 20).strip()
    assert max(map(text_width, lines)) <= 150


def test_long_table_uses_several_pages():
    doc = Document("Title", "Program")
    # a single $ and pairs of it are no formulas
    doc.table([[str(i), "$a_%d$" % i] for i in range(150)], [50, 100], ["No.", "File"])
    doc.finish()
    assert len(doc.pages) == 3
    for i, page in enumerate(doc.pages):
        texts = [t.get_text() for t in page.texts]
        assert "File" in texts and "%d / 3" % (i + 1) in texts
        heights = [(1 - t.get_position()[1]) * HEIGHT for t in page.texts[:-2]]
        assert max(heights) <= BOTTOM
    doc.save(io.BytesIO())


# complete report


def report_texts(doc):
    """Return all texts of the pages and their charts."""
    texts = []
    for page in doc.pages:
        texts += [t.get_text() for t in page.texts]
        texts += [a.get_title() for a in page.axes]
    return texts


def create(app):
    """Create the report and check that the pages can be saved."""
    doc = app.gui.create_report()
    file = io.BytesIO()
    doc.save(file)
    assert file.getvalue().startswith(b"%PDF") and not app.errors
    return report_texts(doc)


@pytest.mark.parametrize(
    "language, name, k",
    [("en", MONO, 1), ("de", MONO, 5), ("en", STEREO, 4), ("de", STEREO_PARTIAL, 1)],
)
def test_report(make_app, examples, language, name, k):
    app = make_app(language)
    gui = app.gui
    app.start(name)
    app.add_folders(*examples(name))
    assert not gui.act_export_report.isEnabled()
    app.calibrate(k=k, r=6)
    assert gui.act_export_report.isEnabled()
    texts = create(app)
    for j in range(gui.n_cameras):
        assert "%.4f px" % gui.rms[j] in texts
        assert "%.4f" % gui.camera_matrix[j][0][0] in texts
        for error in gui.r_error[j]:
            assert "%.4f" % error in texts
        assert ("%.4f" % gui.dev_camera_matrix[j][0][0] in texts) == (k > 1)
    assert "img_07.png" in texts
    stereo = gui.n_cameras == 2
    assert ("%.3f mm" % np.linalg.norm(gui.T_stereo) in texts) == stereo
    assert ("Tx (mm)" in texts) == stereo
    assert (gui._("Results of the groups") in texts) == (k > 1)
    # nothing is noticed
    assert not any(gui._("The images or features were changed")[:20] in t for t in texts)


def test_report_shows_settings_of_the_run(app, examples):
    # the settings of the run are shown, not the ones selected afterwards
    app.start(MONO)
    app.add_folders(*examples(MONO))
    app.gui.p_fix_k3.set(True)
    app.calibrate(k=3, r=5)
    app.gui.p_fix_k3.set(False)
    app.gui.c_k.set(77)
    texts = create(app)
    assert "Fix k3" in texts and "fixed" in texts
    assert "mean of 3 groups with 5 images each" in texts


def test_report_after_changing_images(app, examples, tmp_path):
    app.start(MONO)
    paths = [os.path.join(examples(MONO)[0], "img_%02d.png" % i) for i in range(6)]
    app.add_files(*paths[:5])
    app.calibrate()
    app.click(1)
    app.gui.del_single()
    app.add_files(paths[5])
    texts = create(app)
    assert any("were changed" in t for t in texts)
    # only images with results
    assert "img_01.png" not in texts and "img_05.png" not in texts and "img_04.png" in texts
    # no images with results are left
    for _ in range(4):
        app.click(0)
        app.gui.del_single()
    assert app.names() == ["img_05.png"]
    assert not app.gui.act_export_report.isEnabled()
    app.gui.del_all()
    assert not app.gui.act_export_report.isEnabled()


def test_report_after_moving_a_feature(app, examples):
    app.start(MONO)
    app.add_folders(*examples(MONO))
    app.calibrate()
    app.click(0)
    position = app.gui.detected_features[0][0][0][0]
    app.gui.new_coord_feature[0] = [[float(position[0]) + 3, float(position[1])]]
    app.gui.change_position_feature()
    assert "Not Updated" in app.gui.label_session.text()
    assert any("were changed" in t for t in create(app))


def test_report_marks_bad_images(app, examples):
    app.start(MONO)
    app.add_folders(*examples(MONO))
    app.calibrate(k=1, r=8)
    app.gui.r_error[0][2] *= 10
    texts = create(app)
    assert "Camera 1: the error of these images is more than twice the median: img_02.png" in texts


@pytest.mark.parametrize("name", [MONO, STEREO])
def test_report_of_loaded_parameters(app, examples, tmp_path, name):
    d = ge.DATASETS[name]
    app.start(name)
    app.add_folders(*examples(name))
    # results of groups which do not belong to the loaded parameters
    app.calibrate(k=3, r=6)
    contents = [format_intrinsics(m, c) for m, c in zip(app.gui.camera_matrix, app.gui.dist_coefs)]
    contents.append(format_extrinsics(app.gui.R_stereo, app.gui.T_stereo))
    button = app.open_calibration()
    app.gui.how_to_calibrate.set("Load from file")
    app.gui.modify_play_popup()
    for i in range(3 if len(d.cameras) == 2 else 1):
        path = tmp_path / ("%d.txt" % i)
        path.write_text(contents[i])
        app.choose_files(path)
        app.gui.assign_filename(i)
    button.click()
    app.close_popup()
    texts = create(app)
    assert "parameters loaded from file" in texts and "fixed" in texts
    assert "Results of the groups" not in texts


def test_report_of_text_files(app, tmp_path):
    d = ge.DATASETS[MONO]
    points = ge.feature_points(d)
    points = np.column_stack([points, np.zeros(len(points))])
    np.savetxt(tmp_path / "op.txt", points.reshape(-1), newline=",")
    folder = tmp_path / "points"
    folder.mkdir()
    for i, (r, t) in enumerate(ge.poses(MONO, "perfect")):
        p = cv2.projectPoints(points, r, t, ge.camera_matrix(d.cameras[0]), np.zeros(5))[0]
        np.savetxt(folder / ("$f$_%d.txt" % i), p.reshape(-1), newline=",")
    app.choose_files(tmp_path / "op.txt")
    app.gui.pattern_load.set("Text")
    app.gui.modify_add_session_popup()
    app.gui.image_width.set(d.cameras[0].size[0])
    app.gui.image_height.set(d.cameras[0].size[1])
    app.gui.load_3D_points()
    app.gui.mode_stereo.set(False)
    app.gui.add_session()
    app.add_folders(folder)
    app.calibrate(k=2, r=5)
    texts = create(app)
    assert "54 3D points" in texts and r"\$f\$_0.txt" in texts
    # there are no images to show
    assert "Images with the smallest and largest error" not in texts


def save_report(app, path):
    """Use the menu and enter the path in the dialog."""
    names = []

    def save():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QFileDialog)
        names.append(os.path.basename(dialog.selectedFiles()[0]))
        entry = dialog.findChild(QLineEdit)
        assert entry is not None
        entry.setText(str(path))
        dialog.accept()

    QTimer.singleShot(100, save)
    app.gui.act_export_report.trigger()
    app.update()
    return names


def test_save_and_open_report(app, examples, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(
        QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()) or True
    )
    app.start(MONO)
    app.add_folders(*examples(MONO))
    app.calibrate()
    (name,) = save_report(app, tmp_path / "report")
    assert name.startswith("calibration_report_20")
    # the extension is added
    assert (tmp_path / "report.pdf").read_bytes().startswith(b"%PDF")
    button = next(b for b in app.popup.findChildren(QPushButton) if b.text() == "Open")
    button.click()
    assert [os.path.basename(p) for p in opened] == ["report.pdf"]
    assert not app.popup.isVisible() and QApplication.overrideCursor() is None
    assert not app.errors


def test_report_button(app):
    (button,) = [a for a in app.gui.toolbar.actions() if a.iconText() == "Report"]
    assert button is app.gui.act_export_report
    # the other exports are in the menu
    # with older versions of PySide6 the menu is only valid as long as its action
    export = next(a for a in app.gui.menus[0].actions() if a.text() == "Export")
    assert export.menu().actions() == [
        app.gui.act_export_report,
        app.gui.act_export,
        app.gui.act_export_all,
        app.gui.act_export_features,
    ]


def test_report_can_not_be_saved(app, examples, tmp_path, monkeypatch):
    app.start(MONO)
    app.add_folders(*examples(MONO))
    app.calibrate()
    # like a file opened by another program
    monkeypatch.setattr(app.gui, "ask_new_file", lambda *args: str(tmp_path / "missing" / "a.pdf"))
    app.gui.act_export_report.trigger()
    assert any("can not be saved" in label.text() for label in app.popup.findChildren(QLabel))
    assert QApplication.overrideCursor() is None
    # cancelled
    app.close_popup()
    monkeypatch.setattr(app.gui, "ask_new_file", lambda *args: None)
    app.gui.act_export_report.trigger()
    assert not app.popup.isVisible() and not app.errors
