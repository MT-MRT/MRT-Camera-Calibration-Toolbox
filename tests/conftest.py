import os
import sys
import tkinter as tk

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

import generate_examples as ge  # noqa: E402
from toolboxClass import MRTCalibrationToolbox  # noqa: E402
from tkinter import filedialog  # noqa: E402


@pytest.fixture(scope='session')
def examples():
    """Return a function giving the image folders of an example dataset.

    Missing images are created in the examples folder.
    """
    def get(name, quality='perfect'):
        folders = ge.dataset_folders(name, quality)
        if not all(os.path.isfile(os.path.join(
                f, 'img_%02d.png' % (ge.N_IMAGES - 1))) for f in folders):
            ge.generate(name, quality)
        return folders
    return get


class App:
    """Drives the real GUI, only the file dialogs are replaced."""

    def __init__(self, monkeypatch, language='en'):
        self.monkeypatch = monkeypatch
        self.root = tk.Tk()
        # errors in tkinter callbacks are only printed by default
        self.errors = []
        self.root.report_callback_exception = \
            lambda t, value, tb: self.errors.append(value)
        try:
            self.gui = MRTCalibrationToolbox(self.root, language)
        except Exception:
            # a remaining window would disturb the next tests
            self.root.destroy()
            raise
        self.root.update()

    def start(self, dataset='chessboard_640x480', pattern=None):
        d = ge.DATASETS[dataset]
        self.gui.pattern_type.set(pattern or self.gui._(d.pattern))
        self.gui.pattern_width.set(d.width)
        self.gui.pattern_height.set(d.height)
        self.gui.feature_distance.set(d.distance)
        self.gui.mode_stereo.set(len(d.cameras) == 2)
        self.gui.add_session()
        self.root.update()

    def close_popup(self):
        if self.gui.popup.winfo_exists():
            self.gui.popup.destroy()
        self.root.update()

    def choose_folders(self, *folders):
        answers = iter([str(f) for f in folders])
        self.monkeypatch.setattr(filedialog, 'askdirectory',
                                 lambda **kw: next(answers))

    def add_folders(self, *folders):
        self.choose_folders(*folders)
        self.gui.add_file('f')
        self.close_popup()

    def add_files(self, *files):
        self.monkeypatch.setattr(filedialog, 'askopenfilenames',
                                 lambda **kw: tuple(str(f) for f in files))
        self.gui.add_file('p')
        self.close_popup()

    def open_calibration(self):
        self.gui.play_popup()
        self.root.update()
        return self.gui.m_frm[2].winfo_children()[0]  # calibrate button

    def calibrate(self, k=1, r=None):
        button = self.open_calibration()
        self.gui.c_k.set(k)
        if r is not None:
            self.gui.c_r.set(r)
        self.gui.play(button)
        self.close_popup()

    def click(self, index, state=0):
        listbox = self.gui.listbox
        listbox.see(index)
        x, y, _, _ = listbox.bbox(index)
        for event in ('<Button-1>', '<ButtonRelease-1>'):
            listbox.event_generate(event, x=x + 2, y=y + 2, state=state)
        self.root.update()

    def names(self, camera=0):
        return [os.path.basename(p) for p in self.gui.paths[camera]]


@pytest.fixture
def make_app(monkeypatch):
    """Return a function starting the toolbox, needs a display."""
    # icons and translations are loaded relative to the project folder
    monkeypatch.chdir(ROOT)
    try:
        tk.Tk().destroy()
    except tk.TclError as e:
        pytest.skip('no display: %s' % e)
    apps = []

    def make(language='en'):
        apps.append(App(monkeypatch, language))
        return apps[-1]
    yield make
    for a in apps:
        a.root.destroy()


@pytest.fixture
def app(make_app):
    return make_app()
