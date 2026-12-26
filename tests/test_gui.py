"""Tests of the complete application, need a display (e.g. xvfb-run)."""

import os
import shutil
import threading
import time
import warnings
from tkinter import filedialog, font

import cv2
import generate_examples as ge
import numpy as np
import pytest
from PIL import Image, ImageTk

import toolboxClass._Calibration
import toolboxClass._Load
import toolboxClass.miscTools.hint_label as hint_label
from toolboxClass.export_functions import format_intrinsics
from toolboxClass.miscTools.scaling import automatic_scaling

MONO = "chessboard_640x480"
STEREO = "stereo_640x480_320x240"
CONTROL = 0x4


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
def test_chessboard_sb(make_app, examples, monkeypatch, language):
    def classic(*args, **kwargs):
        raise AssertionError("classic chessboard detector used")

    app = make_app(language)
    app.start(MONO, pattern=app.gui._("Chessboard SB"))
    monkeypatch.setattr(cv2, "findChessboardCorners", classic)
    app.add_files(*files(examples(MONO)[0], *range(6)))
    app.calibrate()
    assert app.gui.n_total.get() == 6
    assert abs(app.gui.camera_matrix[0][0][0] / 700 - 1) < 0.03
    assert app.gui.RMS_array[0] < 0.5


@pytest.mark.parametrize("pattern", ["Chessboard", "Asymmetric Grid", "Symmetric Grid"])
@pytest.mark.parametrize("width, height", [(120, 6), (9, 120), (10**6, 10**6)])
def test_preview_of_large_pattern(app, pattern, width, height):
    app.gui.pattern_type.set(pattern)
    app.gui.pattern_width.set(width)
    app.gui.pattern_height.set(height)
    app.root.update()
    assert not app.errors
    # the preview is back for a size that can be drawn
    app.gui.pattern_width.set(9)
    app.gui.pattern_height.set(6)
    assert app.gui.c_pattern.find_withtag("grid_oval")


def detect_pattern(app, *paths):
    app.monkeypatch.setattr(filedialog, "askopenfilenames", lambda **kw: tuple(map(str, paths)))
    app.gui.add_session_popup()
    app.root.update()
    app.gui.feature_distance.set(12.5)
    app.gui.btn_detect.invoke()
    app.root.update()


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize(
    "name", [MONO, "radon_1280x720", "asymmetric_640x480", "symmetric_800x600"]
)
def test_detect_pattern(make_app, examples, language, name):
    app = make_app(language)
    d = ge.DATASETS[name]
    images = files(examples(name)[0], *range(ge.N_IMAGES))
    detect_pattern(app, *images)
    assert app.gui.pattern_type.get() == app.gui._(d.pattern)
    assert (app.gui.pattern_width.get(), app.gui.pattern_height.get()) == (d.width, d.height)
    # can not be detected, keep the entered value
    assert app.gui.feature_distance.get() == 12.5
    assert app.gui.btn_detect.cget("state") == "normal"
    # the detected values can be used for the import
    app.gui.add_session()
    app.add_files(*images)
    assert app.gui.n_total.get() == ge.N_IMAGES
    assert not app.errors


def test_detect_pattern_without_target(app, tmp_path):
    cv2.imwrite(str(tmp_path / "gray.png"), np.full((480, 640), 128, np.uint8))
    (tmp_path / "broken.png").write_bytes(b"no image")
    detect_pattern(app, tmp_path / "gray.png", tmp_path / "broken.png")
    assert app.gui.label_detect.cget("text") == "No target detected"
    assert app.gui.pattern_type.get() == "Chessboard"
    assert (app.gui.pattern_width.get(), app.gui.pattern_height.get()) == (9, 6)
    assert not app.errors


def test_detect_pattern_cancelled(app):
    detect_pattern(app)
    assert app.gui.label_detect.cget("text") == ""
    assert app.gui.btn_detect.cget("state") == "normal"
    assert not app.errors


def test_popup_closed_during_detection(app, examples, monkeypatch):
    monkeypatch.setattr(toolboxClass._Load, "detect_target", lambda im: ("Symmetric Grid", 7, 6))
    images = files(examples(MONO)[0], 0, 1)
    app.monkeypatch.setattr(filedialog, "askopenfilenames", lambda **kw: tuple(images))
    app.gui.add_session_popup()
    app.root.update()
    # is executed as soon as the detection updates the GUI
    app.root.after(0, app.gui.popup.destroy)
    app.gui.btn_detect.invoke()
    app.root.update()
    assert not app.gui.popup.winfo_exists()
    assert app.gui.pattern_type.get() == "Chessboard"
    assert not app.errors


def popup_texts(app):
    return [str(w["text"]) for w in app.gui.popup.winfo_children() if w.winfo_class() == "Label"]


def popup_canvas(app):
    return next(w for w in app.gui.popup.winfo_children() if w.winfo_class() == "Canvas")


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
    assert app.gui.btn_target["state"] == "disabled"
    app.start(name)
    app.gui.btn_target.invoke()
    app.root.update()
    yes, no = ("Yes", "No") if language == "en" else ("Ja", "Nein")
    assert popup_texts(app)[1::2] == [
        app.gui._(d.pattern),
        str(d.width),
        str(d.height),
        "%g" % d.distance,
        yes if d.stereo else no,
    ]
    canvas = popup_canvas(app)
    ovals = [i for i in canvas.find_all() if canvas.type(i) == "oval"]
    assert len(ovals) == n_ovals
    # everything is visible
    x0, y0, x1, y1 = canvas.bbox("all")
    assert x0 >= -2 and y0 >= -2
    assert x1 <= canvas.winfo_width() and y1 <= canvas.winfo_height()
    app.close_popup()
    app.gui.del_all()
    assert app.gui.btn_target["state"] == "disabled"
    assert not app.errors


def test_show_large_target(app):
    app.gui.pattern_width.set(10**6)
    app.gui.add_session()
    app.gui.btn_target.invoke()
    app.root.update()
    assert popup_canvas(app).winfo_width() < 400
    assert not app.errors


def test_show_target_of_text_session(app, tmp_path):
    path = tmp_path / "points.txt"
    path.write_text("0,0,0,50,0,0,0,100,0,50,100,0")
    app.monkeypatch.setattr(filedialog, "askopenfilenames", lambda **kw: (str(path),))
    app.gui.pattern_load.set("Text")
    app.gui.modify_add_session_popup()
    app.gui.load_3D_points()
    app.gui.add_session()
    app.gui.btn_target.invoke()
    app.root.update()
    assert popup_texts(app)[1::2] == ["4", "240", "320", "No"]
    canvas = popup_canvas(app)
    boxes = np.array([canvas.coords(i) for i in canvas.find_all()])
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
            calls.append(app.button.invoke())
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
    assert app.gui.popup.winfo_exists()
    app.close_popup()


def test_nothing_imported(app, tmp_path):
    cv2.imwrite(str(tmp_path / "blank.png"), np.full((480, 640), 255, np.uint8))
    app.start(MONO)
    app.add_files(tmp_path / "blank.png")
    assert app.gui.n_total.get() == 0
    assert app.gui.btn_play["state"] == "disabled"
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
    app.gui.listbox.select_set(0, "end")
    app.gui.del_single()
    app.root.update()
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
    monkeypatch.setattr(filedialog, "askopenfilenames", lambda **kw: (str(path),))
    app.gui.assign_filename(0)
    app.gui.play(button)
    assert app.gui.rms[0] > 0
    assert app.gui.btn_export["state"] == "normal"
    assert app.gui.btn_export2["state"] == "disabled"


# results when the calibration popup is opened again

METHODS = ["Clustering calculation", "Load from file"]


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
    assert [bool(app.gui.m_frm[i].winfo_ismapped()) for i in (0, 1)] == [
        method == METHODS[1],
        method == METHODS[0],
    ]
    app.close_popup()
    assert np.array_equal(app.gui.camera_matrix[0], matrix)
    assert app.gui.rms[0] == rms and len(app.gui.r_error[0]) == 5
    assert app.gui.fx[0].get() != "-"
    assert app.gui.btn_export["state"] == "normal"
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
    app.gui.play(button)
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
    monkeypatch.setattr(filedialog, "askopenfilenames", lambda **kw: (str(path),))
    app.gui.assign_filename(0)
    # nothing of the previous calibration remains
    assert app.gui.camera_matrix[0][0][0] == 500
    assert not np.any(app.gui.camera_matrix[1])
    assert not np.any(app.gui.dev_camera_matrix)
    assert not np.any(app.gui.T_stereo)
    assert app.gui.btn_export["state"] == "disabled"
    assert app.gui.btn_export2["state"] == "disabled"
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
    assert app.gui.btn_export["state"] == "disabled"


# invalid input and errors


@pytest.mark.parametrize("variable, label", [("c_k", 0), ("c_r", 1)])
def test_empty_calibration_parameter(app, examples, variable, label):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    app.root.setvar(str(getattr(app.gui, variable)), "")
    app.gui.play(button)
    assert "can not be empty" in app.gui.label_msg[label].cget("text")
    assert button["state"] != "disabled"
    assert app.gui.btn_play["relief"] == "raised"


@pytest.mark.parametrize("variable, label", [("image_width", 3), ("image_height", 4)])
def test_empty_image_size(app, variable, label):
    app.gui.pattern_load.set("Text")
    app.gui.modify_add_session_popup()
    app.root.setvar(str(getattr(app.gui, variable)), "")
    app.root.update()
    assert "can not be empty" in app.gui.label_msg[label].cget("text")
    assert not app.errors


def test_opencv_error_during_calibration(app, examples, monkeypatch):
    def fail(*args, **kwargs):
        raise cv2.error("test")

    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    with monkeypatch.context() as m:
        m.setattr(toolboxClass._Calibration, "run_clustering_calibration", fail)
        app.gui.play(button)
    assert app.gui.label_msg[1].cget("text") == "Calibration fails"
    assert button["state"] == "normal"
    assert app.gui.btn_play["relief"] == "raised"
    assert app.gui.btn_export["state"] == "disabled"
    # the next try works
    app.gui.play(button)
    assert app.gui.label_msg[1].cget("text") == ""
    assert app.gui.rms[0] > 0


def test_popup_closed_during_calibration(app, examples, monkeypatch):
    def close(*args, **kwargs):
        app.gui.popup.destroy()
        app.gui.progbar["value"] = 1  # raises TclError

    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    monkeypatch.setattr(toolboxClass._Calibration, "run_clustering_calibration", close)
    with pytest.raises(Exception, match="invalid command name"):
        app.gui.play(button)
    assert app.gui.btn_play["relief"] == "raised"
    assert app.gui.btn_play["state"] == "normal"


# moving a feature


@pytest.mark.parametrize("zoom", [0, 2])
def test_move_feature(app, examples, zoom):
    name = "chessboard_1280x720"
    app.start(name)
    app.add_files(*files(examples(name)[0], 0))
    app.gui.tabControl[0].select(1)
    app.gui.move_feature()
    app.root.update()
    panel = app.gui.list_panel[0][1]
    for _ in range(zoom):
        panel.event_generate("<Button-4>", x=160, y=120)
    app.root.update()
    # click on the position of the image point (400, 300) in the panel
    x, y = app.panel_position(400, 300)
    panel.event_generate("<Button-1>", x=x, y=y)
    app.root.update()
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
    assert app.gui.icono_open.width() > 1


def test_original_tab_after_text_session(app):
    app.gui.pattern_load.set("Text")
    app.gui.modify_add_session_popup()
    app.gui.object_pattern = np.ones((4, 1, 3), np.float32)
    app.gui.add_session()
    assert str(app.gui.tabControl[0].tab(0, "state")) == "disabled"
    app.gui.popupmsg_deleting()
    app.gui.del_all()
    app.gui.add_session_popup()
    app.start(MONO)
    assert str(app.gui.tabControl[0].tab(0, "state")) == "normal"
    assert not app.errors


def test_scroll_to_zoom_limits(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    panel = app.gui.list_panel[0][0]

    def scroll(button, n):
        for _ in range(n):
            panel.event_generate("<Button-%d>" % button, x=50, y=50)
        app.root.update()
        return app.gui.zoomhandler, app.gui.imscale, app.gui.image_offset[0]

    maximum = scroll(4, 10)
    assert maximum[0] == 10
    assert scroll(4, 1) == maximum
    assert scroll(4, 2) == maximum
    assert scroll(5, 1)[0] == 9
    assert scroll(5, 12)[0] == 0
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
        charts = [
            app.gui.bar[i][j].get_tk_widget() for i in range(2) for j in range(app.gui.n_cameras)
        ]
        for j, camera in enumerate(ge.DATASETS[name].cameras):
            image, panel = app.gui.img[j][0], app.gui.list_panel[j][0]
            width, height = panel.winfo_width(), panel.winfo_height()
            # as large as possible with the proportions of the original image
            assert image.width() / image.height() == pytest.approx(
                camera.size[0] / camera.size[1], rel=0.02
            )
            assert image.width() == width or image.height() == height
            assert image.width() <= width and image.height() <= height
            # in the center
            x, y = panel.coords("all")
            assert abs(2 * x + image.width() - width) <= 1
            assert abs(2 * y + image.height() - height) <= 1
        # everything is inside of the window
        for widget in charts + [app.gui.tabControl[j] for j in range(app.gui.n_cameras)]:
            assert (
                widget.winfo_rootx() + widget.winfo_width()
                <= app.root.winfo_rootx() + app.root.winfo_width()
            )
            assert (
                widget.winfo_rooty() + widget.winfo_height()
                <= app.root.winfo_rooty() + app.root.winfo_height()
            )
        return (
            app.gui.img[0][0].height(),
            charts[0].winfo_width(),
            charts[0].winfo_height(),
        )

    # smaller than the minimum size
    app.resize(200, 200)
    assert (app.root.winfo_width(), app.root.winfo_height()) == app.root.minsize()
    small = sizes()
    app.resize(app.root.minsize()[0] + 700, app.root.minsize()[1] + 400)
    large = sizes()
    assert all(np.array(large) > small)
    app.resize(200, 200)
    assert sizes() == small
    assert not app.errors


@pytest.mark.parametrize("position", [(0, 0), (150, 100), (500, 200)])
def test_zoomed_image(app, examples, position):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], 0))
    app.wait(0.3)
    panel = app.gui.list_panel[0][0]
    original = Image.fromarray(app.gui.img_original[0][0])
    for step in range(10):
        panel.event_generate("<Button-4>", x=position[0], y=position[1])
        app.root.update()
        # also visible after zooming to a point next to the image
        assert app.gui.img[0][0]
        shown = np.asarray(ImageTk.getimage(app.gui.img[0][0]).convert("L"), float)
        # not larger than the panel
        assert shown.shape[1] <= panel.winfo_width() and shown.shape[0] <= panel.winfo_height()
        if step not in (0, 4):
            continue
        # the same as the visible part of the complete enlarged image
        w, h = [round(s * app.gui.imscale) for s in app.gui.image_size(0)]
        x0, y0 = app.gui.image_offset[0]
        x, y = panel.coords(app.gui.list_image_on_panel[0][0])
        left, top = max(round(x - x0), 0), max(round(y - y0), 0)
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
    for _ in range(3):
        panel.event_generate("<Button-4>", x=150, y=60)
    app.root.update()

    def center():
        return app.gui.panel_to_image(0, panel.winfo_width() / 2, panel.winfo_height() / 2)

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
    assert not app.gui.frm[6].winfo_viewable()
    assert not app.errors


# tooltips, deprecated functions and language


def test_hint_is_shown_and_removed(app, monkeypatch):
    def wait(seconds):
        end = time.time() + seconds
        while time.time() < end:
            app.root.update()
            time.sleep(0.01)

    monkeypatch.setattr(hint_label.MyHintLabel, "POPUP_TIME", 100, raising=False)
    threads = threading.active_count()
    app.gui.entry_mouse_enter(None, "first")
    # tkinter must only be used by the main thread, a waiting thread also
    # delays the end of the program
    assert threading.active_count() == threads
    hint = app.gui.my_hint_label
    app.root.update()
    assert not hint.winfo_viewable()
    wait(0.3)
    assert hint.winfo_viewable()
    assert hint.attributes("-alpha") == pytest.approx(0.85, abs=0.01)
    # removed before it is shown
    app.gui.entry_mouse_enter(None, "second")
    assert not hint.winfo_exists()
    app.gui.entry_mouse_leave(None)
    assert app.gui.my_hint_label is None
    wait(0.3)
    assert not app.errors


@pytest.mark.parametrize("language", ["en", "de"])
def test_all_toolbar_widgets_have_hints(make_app, examples, language):
    app = make_app(language)
    app.start(MONO)
    app.add_files(files(examples(MONO)[0], 0)[0])
    # also shows the widgets to select and change a feature
    app.gui.btn_move_feature.invoke()
    app.root.update()
    widgets = app.gui.frm[0].winfo_children()
    assert app.gui.select_feature in widgets
    messages = set()
    for widget in widgets:
        assert widget.winfo_viewable()
        app.gui.entry_mouse_leave(None)
        widget.event_generate("<Enter>")
        assert app.gui.my_hint_label is not None, widget
        messages.add(app.gui.my_hint_label.message)
    assert len(messages) == len(widgets)
    assert not app.errors


def test_hint_stays_inside_of_frame(app, monkeypatch):
    monkeypatch.setattr(hint_label.MyHintLabel, "POPUP_TIME", 100)
    app.close_popup()

    def move(x, y):
        app.root.event_generate("<Motion>", warp=True, x=x, y=y)
        end = time.time() + 0.3
        while time.time() < end:
            app.root.update()
            time.sleep(0.01)

    def position(widget):
        return (
            widget.winfo_rootx() - app.root.winfo_rootx(),
            widget.winfo_rooty() - app.root.winfo_rooty(),
        )

    # a frame with labels which do not cover it completely
    frame = app.gui.frm[3]
    x, y = position(frame)
    label = next(
        w for w in frame.winfo_children() if w.winfo_class() == "Label" and w.winfo_x() > 5
    )
    x_label, y_label = position(label)
    y_label += label.winfo_height() // 2
    move(x + 2, y_label)
    hint = app.gui.my_hint_label
    assert hint.winfo_viewable()
    # from the frame to the label and back
    move(x_label + 5, y_label)
    assert app.gui.my_hint_label is hint
    move(x + 2, y_label)
    assert app.gui.my_hint_label is hint
    # to another frame
    move(*[p + 5 for p in position(app.gui.listbox)])
    assert not hint.winfo_exists()
    assert app.gui.my_hint_label.message != hint.message
    # to a widget without hint
    move(app.root.winfo_width() - 2, 2)
    assert app.gui.my_hint_label is None
    assert not app.errors


def test_no_deprecated_functions(make_app, examples):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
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
    assert app.gui.btn_change_feature["text"] == "Aendern"
    assert app.gui.ax[0][0].get_ylabel() == "Pixel"
    app.gui.how_to_calibrate.set("Laden aus Datei")
    app.open_calibration()
    texts = [w["text"] for w in app.gui.m_frm[0].winfo_children() if w.winfo_class() == "Button"]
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
    app.gui.clickpoint_to_image()
    for x, y, _, expected in (only_second, different):
        app.gui.list_panel[1][0].event_generate("<Button-1>", x=x, y=y)
        app.root.update()
        assert app.gui.index.get() == expected
        assert app.gui.listbox.curselection() == (expected,)
    assert not app.errors


# selection in the data browser


def test_click_and_shift_click(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    app.click(1)
    assert app.gui.listbox.curselection() == (1,)
    app.click(3, state=0x1)
    assert app.gui.listbox.curselection() == (1, 2, 3)


def test_control_click(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(5)))
    app.click(1)
    app.click(3, state=CONTROL)
    app.click(4, state=CONTROL)
    assert app.gui.listbox.curselection() == (1, 3, 4)
    app.click(3, state=CONTROL)
    assert app.gui.listbox.curselection() == (1, 4)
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
        chart = gui.bar[0][0].get_tk_widget()
        return (
            [gui.icono_open.width(), gui.list_panel[0][0].winfo_reqwidth()],
            font.Font(app.root, name="TkDefaultFont", exists=True).metrics("linespace"),
            [chart.winfo_reqwidth(), chart.winfo_reqheight()],
        )

    (images, text, chart), (images_2, text_2, chart_2) = sizes(1), sizes(2)
    assert np.allclose(np.divide(images_2, images), 2, atol=0.05)
    # some Python versions of uv only have a single font with a fixed size
    if len(font.families()) > 1:
        assert text_2 / text == pytest.approx(2, abs=0.25)
    # the charts depend on the screen size and are not scaled again
    assert np.allclose(chart_2, chart, rtol=0.02)


def test_click_in_scaled_image(make_app, examples):
    app = make_app(scaling=2)
    name = "chessboard_1280x720"
    app.start(name)
    app.add_files(*files(examples(name)[0], 0))
    app.gui.tabControl[0].select(1)
    app.gui.move_feature()
    app.root.update()
    assert app.gui.img[0][1].width() > 600
    x, y = app.panel_position(400, 300)
    app.gui.list_panel[0][1].event_generate("<Button-1>", x=x, y=y)
    app.root.update()
    assert np.allclose(app.gui.new_coord_feature[0], [[400, 300]], atol=2)
    assert not app.errors
