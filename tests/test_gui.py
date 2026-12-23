"""Tests of the complete application, need a display (e.g. xvfb-run)."""
import os
import shutil

import cv2
import generate_examples as ge
import numpy as np
import pytest
import toolboxClass._Calibration
import toolboxClass._Load
from tkinter import filedialog
from toolboxClass.export_functions import format_intrinsics

MONO = 'chessboard_640x480'
STEREO = 'stereo_640x480_320x240'
CONTROL = 0x4


def files(folder, *indices):
    return [os.path.join(folder, 'img_%02d.png' % i) for i in indices]


def copy(folder, target, *indices):
    """Copy some images to a new folder."""
    target.mkdir(parents=True, exist_ok=True)
    for f in files(folder, *indices):
        shutil.copy(f, target)
    return target


# workflow

@pytest.mark.parametrize('quality', ge.QUALITIES)
@pytest.mark.parametrize('name', list(ge.DATASETS))
def test_import_and_calibrate(app, examples, name, quality):
    app.start(name)
    app.add_folders(*examples(name, quality))
    assert app.gui.n_total.get() == ge.N_IMAGES
    app.calibrate()
    for j, camera in enumerate(ge.DATASETS[name].cameras):
        assert abs(app.gui.camera_matrix[j][0][0] / camera.fx - 1) < .03
        assert 0 < app.gui.rms[j] < .5
    assert app.gui.RMS_array[0] < .5
    assert not app.errors


# pattern types

@pytest.mark.parametrize('language', ['en', 'de'])
def test_chessboard_sb(make_app, examples, monkeypatch, language):
    def classic(*args, **kwargs):
        raise AssertionError('classic chessboard detector used')
    app = make_app(language)
    app.start(MONO, pattern=app.gui._('Chessboard SB'))
    monkeypatch.setattr(cv2, 'findChessboardCorners', classic)
    app.add_files(*files(examples(MONO)[0], *range(6)))
    app.calibrate()
    assert app.gui.n_total.get() == 6
    assert abs(app.gui.camera_matrix[0][0][0] / 700 - 1) < .03
    assert app.gui.RMS_array[0] < .5


# import of stereo pairs

def test_stereo_repeated_pairs_are_skipped(app, examples, tmp_path):
    cam1, cam2 = examples(STEREO)
    app.start(STEREO)
    app.add_folders(copy(cam1, tmp_path / 'a', 0, 1, 2),
                    copy(cam2, tmp_path / 'b', 0, 1, 2))
    copy(cam1, tmp_path / 'a', 3)
    copy(cam2, tmp_path / 'b', 3)
    app.add_folders(tmp_path / 'a', tmp_path / 'b')
    assert app.names(0) == app.names(1) == \
        ['img_00.png', 'img_01.png', 'img_02.png', 'img_03.png']
    assert not app.errors


def test_stereo_different_number_of_files(app, examples, tmp_path):
    cam1, cam2 = examples(STEREO)
    app.start(STEREO)
    app.add_folders(copy(cam1, tmp_path / 'a', 0, 1),
                    copy(cam2, tmp_path / 'b', 0, 1, 2, 3))
    assert app.gui.paths == [[], []]


def test_stereo_second_folder_cancelled(app, examples, tmp_path):
    app.start(STEREO)
    app.add_folders(copy(examples(STEREO)[0], tmp_path / 'a', 0, 1), '')
    assert app.gui.paths == [[], []]


def test_stereo_file_repeated_for_one_camera(app, examples, tmp_path):
    cam1, cam2 = examples(STEREO)
    app.start(STEREO)
    app.add_folders(copy(cam1, tmp_path / 'a', 0, 1),
                    copy(cam2, tmp_path / 'b', 0, 1))
    # first camera: new, new - second camera: repeated, new
    copy(cam2, tmp_path / 'b', 3)
    os.remove(tmp_path / 'b' / 'img_01.png')
    app.add_folders(copy(cam1, tmp_path / 'c', 2, 3), tmp_path / 'b')
    assert app.names(0) == app.names(1) == \
        ['img_00.png', 'img_01.png', 'img_03.png']
    assert not app.errors


def test_stereo_repeated_and_rejected(app, examples, tmp_path):
    cam1, cam2 = examples(STEREO)
    app.start(STEREO)
    app.add_folders(copy(cam1, tmp_path / 'a', 0, 1),
                    copy(cam2, tmp_path / 'b', 0, 1))
    for i in (2, 3):
        copy(cam1, tmp_path / 'a', i)
        copy(cam2, tmp_path / 'c', i)
    # images 1 to 3 for both cameras: repeated, no target visible, valid
    os.remove(tmp_path / 'a' / 'img_00.png')
    copy(cam2, tmp_path / 'c', 1)
    cv2.imwrite(str(tmp_path / 'c' / 'img_02.png'),
                np.full((240, 320), 255, np.uint8))
    app.add_folders(tmp_path / 'a', tmp_path / 'c')
    assert app.names(0) == app.names(1) == \
        ['img_00.png', 'img_01.png', 'img_03.png']
    assert not app.errors


def test_stereo_import_cancelled(app, examples, monkeypatch):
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
    monkeypatch.setattr(toolboxClass._Load, 'detect_features',
                        detect_and_cancel)
    monkeypatch.setattr(app.gui, 'popupmsg', get_button)
    app.add_folders(*examples(STEREO))
    assert app.names(0) == app.names(1)
    assert 0 < app.gui.n_total.get() < ge.N_IMAGES
    assert not app.errors


@pytest.mark.parametrize('name', [MONO, STEREO])
def test_import_text_files(app, tmp_path, name):
    d = ge.DATASETS[name]
    points = ge.feature_points(d)
    points = np.column_stack([points, np.zeros(len(points))])
    # only one image size can be entered for text files
    cameras = [d.cameras[0]] * len(d.cameras)
    np.savetxt(tmp_path / 'op.txt', points.reshape(-1), newline=',')
    folders = [tmp_path / str(j) for j in range(len(cameras))]
    for j, camera in enumerate(cameras):
        folders[j].mkdir()
        for i, (r, t) in enumerate(ge.poses(name, 'perfect')):
            p = cv2.projectPoints(points, *ge.camera_pose(r, t, j),
                                  ge.camera_matrix(camera), np.zeros(5))[0]
            np.savetxt(folders[j] / ('f_%d.txt' % i), p.reshape(-1),
                       newline=',')
    app.gui.pattern_load.set('Text')
    app.gui.modify_add_session_popup()
    app.gui.image_width.set(d.cameras[0].size[0])
    app.gui.image_height.set(d.cameras[0].size[1])
    app.gui.load_files[0] = (str(tmp_path / 'op.txt'),)
    app.gui.check_errors_and_plot()
    app.gui.mode_stereo.set(len(d.cameras) == 2)
    app.gui.add_session()
    app.add_folders(*folders)
    assert app.gui.n_total.get() == ge.N_IMAGES
    app.calibrate()
    for j, camera in enumerate(cameras):
        assert abs(app.gui.camera_matrix[j][0][0] / camera.fx - 1) < .01
    assert not app.errors


def test_nothing_imported(app, tmp_path):
    cv2.imwrite(str(tmp_path / 'blank.png'), np.full((480, 640), 255, np.uint8))
    app.start(MONO)
    app.add_files(tmp_path / 'blank.png')
    assert app.gui.n_total.get() == 0
    assert app.gui.btn_play['state'] == 'disabled'
    assert not app.errors


# changing the images after a calibration

@pytest.mark.parametrize('name', [MONO, STEREO])
def test_add_images_after_calibration(app, examples, tmp_path, name):
    folders = examples(name)
    app.start(name)
    app.add_folders(*[copy(f, tmp_path / str(j), *range(5))
                      for j, f in enumerate(folders)])
    app.calibrate()
    for j, f in enumerate(folders):
        copy(f, tmp_path / str(j), 5, 6)
    app.add_folders(*[tmp_path / str(j) for j in range(len(folders))])
    assert app.gui.n_total.get() == 7
    assert 'Not Updated' in app.gui.ax[0][0].get_title()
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
    assert 'Not Updated' not in app.gui.ax[0][0].get_title()
    assert not app.errors


def test_delete_all_images_after_calibration(app, examples):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    app.calibrate()
    app.gui.listbox.select_set(0, 'end')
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
    samples = (tmp_path / 'samples.txt').read_text()
    assert [os.path.basename(p) for p in samples.strip('[]\n').split(',')] \
        == ['img_%02d.png' % i for i in range(5)]


def test_export_all_disabled_for_loaded_parameters(app, examples, tmp_path,
                                                   monkeypatch):
    camera = ge.DATASETS[MONO].cameras[0]
    path = tmp_path / 'intrinsics.txt'
    path.write_text(format_intrinsics(ge.camera_matrix(camera),
                                      np.zeros((5, 1))))
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    app.gui.how_to_calibrate.set('Load from file')
    app.gui.modify_play_popup()
    monkeypatch.setattr(filedialog, 'askopenfilenames',
                        lambda **kw: (str(path),))
    app.gui.assign_filename(0)
    app.gui.play(button)
    assert app.gui.rms[0] > 0
    assert app.gui.btn_export['state'] == 'normal'
    assert app.gui.btn_export2['state'] == 'disabled'


# invalid input and errors

@pytest.mark.parametrize('variable, label', [('c_k', 0), ('c_r', 1)])
def test_empty_calibration_parameter(app, examples, variable, label):
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    app.root.setvar(str(getattr(app.gui, variable)), '')
    app.gui.play(button)
    assert 'can not be empty' in app.gui.label_msg[label].cget('text')
    assert button['state'] != 'disabled'
    assert app.gui.btn_play['relief'] == 'raised'


@pytest.mark.parametrize('variable, label',
                         [('image_width', 3), ('image_height', 4)])
def test_empty_image_size(app, variable, label):
    app.gui.pattern_load.set('Text')
    app.gui.modify_add_session_popup()
    app.root.setvar(str(getattr(app.gui, variable)), '')
    app.root.update()
    assert 'can not be empty' in app.gui.label_msg[label].cget('text')
    assert not app.errors


def test_opencv_error_during_calibration(app, examples, monkeypatch):
    def fail(*args, **kwargs):
        raise cv2.error('test')
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    with monkeypatch.context() as m:
        m.setattr(toolboxClass._Calibration, 'run_clustering_calibration',
                  fail)
        app.gui.play(button)
    assert app.gui.label_msg[1].cget('text') == 'Calibration fails'
    assert button['state'] == 'normal'
    assert app.gui.btn_play['relief'] == 'raised'
    assert app.gui.btn_export['state'] == 'disabled'
    # the next try works
    app.gui.play(button)
    assert app.gui.label_msg[1].cget('text') == ''
    assert app.gui.rms[0] > 0


def test_popup_closed_during_calibration(app, examples, monkeypatch):
    def close(*args, **kwargs):
        app.gui.popup.destroy()
        app.gui.progbar['value'] = 1  # raises TclError
    app.start(MONO)
    app.add_files(*files(examples(MONO)[0], *range(4)))
    button = app.open_calibration()
    monkeypatch.setattr(toolboxClass._Calibration,
                        'run_clustering_calibration', close)
    with pytest.raises(Exception, match='invalid command name'):
        app.gui.play(button)
    assert app.gui.btn_play['relief'] == 'raised'
    assert app.gui.btn_play['state'] == 'normal'


# moving a feature

@pytest.mark.xfail(strict=True, reason='y is scaled with the width')
@pytest.mark.parametrize('zoom', [0, 2])
def test_move_feature(app, examples, zoom):
    name = 'chessboard_1280x720'
    app.start(name)
    app.add_files(*files(examples(name)[0], 0))
    app.gui.tabControl[0].select(1)
    app.gui.move_feature()
    app.root.update()
    panel = app.gui.list_panel[0][1]
    for _ in range(zoom):
        panel.event_generate('<Button-4>', x=160, y=120)
    app.root.update()
    # click on the position of the image point (400, 300) in the panel
    x0, y0 = panel.coords('all')
    panel.event_generate(
        '<Button-1>',
        x=round(x0 + 400 * app.gui.imscale * 320 / 1280),
        y=round(y0 + 300 * app.gui.imscale * 240 / 720))
    app.root.update()
    app.gui.popupmsg_changes()
    app.gui.change_position_feature()
    # one pixel of the panel corresponds to 4 x 3 pixels of the image
    assert np.allclose(app.gui.detected_features[0][0][0], [[400, 300]],
                       atol=3)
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
    assert app.names() == ['img_00.png', 'img_02.png', 'img_03.png']
    assert not app.errors
