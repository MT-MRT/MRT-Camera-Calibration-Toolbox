import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
# No display is needed and no windows are shown. To see them use the name of
# another platform, e.g. QT_QPA_PLATFORM=xcb or wayland.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import generate_examples as ge  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow  # noqa: E402

from toolboxClass import MRTCalibrationToolbox  # noqa: E402


@pytest.fixture(scope="session")
def examples():
    """Return a function giving the image folders of an example dataset.

    Missing images are created in the examples folder.
    """

    def get(name, quality="perfect"):
        folders = ge.dataset_folders(name, quality)
        if not all(
            os.path.isfile(os.path.join(f, "img_%02d.png" % (ge.N_IMAGES - 1))) for f in folders
        ):
            ge.generate(name, quality)
        return folders

    return get


class App:
    """Drives the real GUI, only the file dialogs are replaced."""

    def __init__(self, monkeypatch, language="en", scaling=1):
        self.monkeypatch = monkeypatch
        # errors in slots and event handlers are only printed by default
        self.errors = []
        monkeypatch.setattr(sys, "excepthook", lambda t, value, tb: self.errors.append(value))
        self.root = QMainWindow()
        self.gui = MRTCalibrationToolbox(self.root, language, scaling=scaling)
        self.update()

    def update(self):
        QApplication.processEvents()

    def close(self):
        if self.gui.popup is not None:
            self.gui.popup.close()
        self.root.close()
        # matplotlib draws charts later, this fails or crashes for deleted ones
        charts = [*sum(self.gui.bar, []), self.gui.scene.canvas]
        self.update()
        self.wait_until(lambda: not any(c._draw_pending for c in charts))
        self.root.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def start(self, dataset="chessboard_640x480", pattern=None):
        d = ge.DATASETS[dataset]
        self.gui.pattern_type.set(pattern or self.gui._(d.pattern))
        self.gui.pattern_width.set(d.width)
        self.gui.pattern_height.set(d.height)
        self.gui.feature_distance.set(d.distance)
        self.gui.mode_stereo.set(len(d.cameras) == 2)
        self.gui.partial_target.set(d.partial)
        if d.partial:
            # a session can not be started when they are unknown
            self.gui.target_dots = set(ge.RADON_MARKERS)
        self.gui.add_session()
        # the images are adapted to the new size of the window
        self.wait(0.1)

    @property
    def popup(self):
        assert self.gui.popup is not None
        return self.gui.popup

    def close_popup(self):
        self.popup.close()
        self.update()

    def choose_folders(self, *folders):
        answers = iter([str(f) for f in folders])
        self.monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *args, **kw: next(answers)
        )

    def choose_files(self, *files):
        self.monkeypatch.setattr(
            QFileDialog, "getOpenFileNames", lambda *args, **kw: ([str(f) for f in files], "")
        )

    def select_session_folders(self, *folders):
        """Select the folders of the cameras in the dialog for a new session."""
        self.choose_folders(*folders)
        self.gui.mode_stereo.set(len(folders) == 2)
        for j in range(len(folders)):
            self.gui.folder_rows[j][0].click()
        self.update()

    def add_folders(self, *folders):
        self.choose_folders(*folders)
        self.gui.add_file("f")
        self.close_popup()

    def add_files(self, *files):
        self.choose_files(*files)
        self.gui.add_file("p")
        self.close_popup()

    def open_calibration(self):
        self.gui.play_popup()
        self.update()
        return self.gui.btn_calibrate

    def calibrate(self, k=1, r=None):
        button = self.open_calibration()
        self.gui.c_k.set(k)
        if r is not None:
            self.gui.c_r.set(r)
        button.click()
        self.close_popup()

    def click(self, index, modifier=Qt.KeyboardModifier.NoModifier):
        """Click on an image in the data browser."""
        listbox = self.gui.listbox
        item = listbox.item(index)
        listbox.scrollToItem(item)
        position = listbox.visualItemRect(item).center()
        QTest.mouseClick(listbox.viewport(), Qt.MouseButton.LeftButton, modifier, position)
        self.update()

    def click_panel(self, panel, x, y):
        no_modifier = Qt.KeyboardModifier.NoModifier
        QTest.mouseClick(panel, Qt.MouseButton.LeftButton, no_modifier, QPoint(x, y))
        self.update()

    def scroll(self, panel, x, y, steps=1, angle=120):
        """Rotate the mouse wheel, negative steps zoom out."""
        for _ in range(abs(steps)):
            event = QWheelEvent(
                QPointF(x, y),
                QPointF(panel.mapToGlobal(QPoint(x, y))),
                QPoint(),
                QPoint(0, angle if steps > 0 else -angle),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            QApplication.sendEvent(panel, event)
        self.update()

    def wait(self, seconds):
        # QTest.qWait() is missing in older versions of PySide6
        end = time.time() + seconds
        while time.time() < end:
            self.update()
            time.sleep(0.01)

    def wait_until(self, condition, seconds=10):
        """Wait until the function returns true, a busy computer can be slow."""
        end = time.time() + seconds
        while not condition():
            assert time.time() < end, "timeout"
            self.wait(0.02)

    def resize(self, width, height):
        self.root.resize(width, height)
        self.wait(0.2)

    def panel_position(self, x, y, camera=0):
        """Return the position in the panel for a pixel of the original image."""
        size = self.gui.size[camera]
        assert size, "no image"
        height, width = size
        w, h = self.gui.image_size(camera)
        x0, y0 = self.gui.image_offset[camera]
        scale = self.gui.imscale
        return round(x0 + x * scale * w / width), round(y0 + y * scale * h / height)

    def names(self, camera=0):
        return [os.path.basename(p) for p in self.gui.paths[camera]]


@pytest.fixture(scope="session")
def qt_application():
    # the dialogs of the desktop can not be controlled by the tests
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    return QApplication([])


@pytest.fixture(autouse=True)
def settings_folder(tmp_path_factory):
    """Neither use nor change the settings of the user."""
    folder = str(tmp_path_factory.mktemp("settings"))
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, folder)


@pytest.fixture
def make_app(monkeypatch, qt_application):
    """Return a function starting the toolbox."""
    apps = []

    def make(language="en", scaling=1):
        apps.append(App(monkeypatch, language, scaling))
        return apps[-1]

    yield make
    for a in apps:
        a.close()


@pytest.fixture
def app(make_app):
    return make_app()
