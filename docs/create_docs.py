"""Create the screenshots, the animation and the PDF of the user manual.

Usage (from the project folder), "make docs" does all of it:

    python docs/create_docs.py images    # docs/images/ and the animation, uses the toolbox
    python docs/create_docs.py pdf       # docs/UserManual.pdf, needs markdown and weasyprint

The toolbox is controlled by this script and draws its windows without a display.
"""

import base64
import io
import os
import re
import sys
import tempfile

DOCS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DOCS)
IMAGES = os.path.join(DOCS, "images")
ANIMATION = os.path.join(DOCS, "example_single_chessboard.gif")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

BAR = "#3b3f46"
BORDER = 10


class Demo:
    """Drives the toolbox and takes pictures of its windows."""

    def __init__(self, size):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import numpy as np
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication, QMainWindow

        from toolboxClass import MRTCalibrationToolbox
        from toolboxClass.miscTools.theme import apply_theme

        # the same images are selected for each group every time
        np.random.seed(0)
        # neither use nor change the settings of the user
        folder = tempfile.mkdtemp()
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, folder)
        self.application = QApplication.instance() or QApplication([])
        self.window = QMainWindow()
        self.gui = MRTCalibrationToolbox(self.window, "en", scaling=1)
        apply_theme("light")
        # sessions would change the size
        self.window.setFixedSize(*size)
        self.wait()

    def wait(self, milliseconds=200):
        from PySide6.QtTest import QTest

        QTest.qWait(milliseconds)

    def close(self):
        self.dialog.close()
        self.window.close()
        self.wait()

    def grab(self, widget):
        """Return the picture of a widget."""
        from PIL import Image
        from PySide6.QtCore import QBuffer

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.WriteOnly)
        widget.grab().save(buffer, "PNG")
        return Image.open(io.BytesIO(buffer.data().data())).convert("RGB")

    @property
    def dialog(self):
        """The current or last dialog."""
        assert self.gui.popup is not None
        return self.gui.popup

    def picture_of_dialog(self):
        """Return the picture of the open dialog with a title bar."""
        return add_title(self.grab(self.dialog), self.dialog.windowTitle())

    def choose(self, files=(), folders=()):
        """Set the answers of the next file dialogs."""
        from PySide6.QtWidgets import QFileDialog

        answers = iter(folders)
        functions = {
            "getOpenFileNames": lambda *args, **kwargs: (list(files), ""),
            "getExistingDirectory": lambda *args, **kwargs: next(answers),
        }
        for name, function in functions.items():
            setattr(QFileDialog, name, function)

    def configure(self, dataset):
        """Enter the parameters of an example in the dialog for a new session."""
        import generate_examples as ge

        d = ge.DATASETS[dataset]
        self.gui.pattern_type.set(d.pattern)
        self.gui.partial_target.set(d.partial)
        self.gui.pattern_width.set(d.width)
        self.gui.pattern_height.set(d.height)
        self.gui.feature_distance.set(d.distance)
        self.gui.mode_stereo.set(len(d.cameras) == 2)

    def start(self, dataset):
        """Start a session with the images of an example, the import dialog stays open."""
        import generate_examples as ge

        self.configure(dataset)
        for j, folder in enumerate(example_folders(dataset)):
            self.gui.set_session_folder(j, folder)
        if ge.DATASETS[dataset].partial:
            self.gui.target_dots = set(ge.RADON_MARKERS)
        self.gui.add_session()
        self.wait()

    def calibrate(self, k=6, r=6):
        """Calibrate, the dialog stays open."""
        self.gui.act_run.trigger()
        self.gui.c_k.set(k)
        self.gui.c_r.set(r)
        self.gui.btn_calibrate.click()
        self.wait()

    def show(self, tab, image=0):
        self.gui.act_views[tab].trigger()
        self.gui.updateSelectionperclick(image + 1, 0)
        self.wait()


def example_folders(dataset, quality="imperfect"):
    """Return the image folders of an example, missing images are created."""
    import generate_examples as ge

    folders = ge.dataset_folders(dataset, quality)
    if not all(os.path.isfile(os.path.join(f, "img_07.png")) for f in folders):
        ge.generate(dataset, quality)
    return folders


def text_font(size, bold=False):
    from matplotlib import font_manager
    from PIL import ImageFont

    weight = "bold" if bold else "normal"
    properties = font_manager.FontProperties(family="DejaVu Sans", weight=weight)
    return ImageFont.truetype(font_manager.findfont(properties), size)


def add_title(image, title):
    """Add the title bar and border of a window."""
    from PIL import Image, ImageDraw

    height = 26
    result = Image.new("RGB", (image.width + 2, image.height + height + 1), BAR)
    result.paste(image, (1, height))
    position = (result.width / 2, height / 2)
    ImageDraw.Draw(result).text(position, title, "white", text_font(12, True), "mm")
    return result


def add_margin(image):
    """Add some space with the color of the window around a part of it."""
    from PIL import ImageOps

    return ImageOps.expand(image, 8, image.getpixel((0, 0)))


def combine(images, columns):
    """Place images in a table with a white background."""
    from PIL import Image

    rows = [images[i : i + columns] for i in range(0, len(images), columns)]
    width = max(sum(im.width + BORDER for im in row) for row in rows) - BORDER
    heights = [max(im.height for im in row) for row in rows]
    result = Image.new("RGB", (width, sum(heights) + BORDER * (len(rows) - 1)), "white")
    y = 0
    for row, height in zip(rows, heights):
        x = 0
        for im in row:
            result.paste(im, (x, y))
            x += im.width + BORDER
        y += height + BORDER
    return result


def save(image, name):
    path = os.path.join(IMAGES, name + ".png")
    # fewer colors reduce the size of the repository
    image.quantize(255, dither=0).save(path, optimize=True)
    print(path, image.size)


def draw_targets():
    """Draw one target of each type."""
    import generate_examples as ge
    from PIL import Image, ImageOps

    images = []
    for name in ("chessboard_640x480", "radon_1280x720", "asymmetric_640x480", "symmetric_800x600"):
        im = Image.fromarray(ge.draw_target(ge.DATASETS[name])[0])
        im = ImageOps.contain(im, (330, 220), Image.Resampling.LANCZOS)
        images.append(ImageOps.pad(im, (340, 230), color=255).convert("RGB"))
    save(combine(images, 4), "targets")


def draw_report(gui):
    """Draw the first pages of the calibration report."""
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image, ImageOps

    images = []
    for page in gui.create_report().pages[:3]:
        page.set_dpi(100)
        canvas = FigureCanvasAgg(page)
        canvas.draw()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
        images.append(ImageOps.expand(image, 1, "#808080"))
    save(combine(images, 3), "report")


def create_images():
    """Create all screenshots of the manual."""
    os.makedirs(IMAGES, exist_ok=True)
    draw_targets()

    # stereo session
    demo = Demo((1200, 800))
    gui = demo.gui
    demo.configure("stereo_640x480_320x240")
    for j, folder in enumerate(example_folders("stereo_640x480_320x240")):
        gui.set_session_folder(j, folder)
    demo.wait()
    save(demo.picture_of_dialog(), "session")
    demo.start("stereo_640x480_320x240")
    save(demo.picture_of_dialog(), "import")
    demo.dialog.close()
    demo.calibrate()
    save(demo.picture_of_dialog(), "calibrate")
    demo.dialog.close()
    demo.show(1)
    save(add_title(demo.grab(demo.window), demo.window.windowTitle()), "overview")
    save(demo.grab(gui.toolbar).crop((0, 0, 620, gui.toolbar.height())), "toolbar")
    tabs = []
    for tab in range(1, 5):
        demo.show(tab)
        tabs.append(demo.grab(gui.tabs))
    save(combine(tabs, 2), "tabs")
    draw_report(gui)
    # fixed parameters of the first camera and one of the second camera
    gui.act_run.trigger()
    for name, value in (("fx", "700"), ("fy", "700"), ("cx", "324.5"), ("cy", "236.5")):
        gui.fixed_values[0][name].set(value)
    gui.fix_group[0]["fx", "fy"].set(True)
    gui.fix_group[0]["cx", "cy"].set(True)
    gui.fix_group[1][("k3",)].set(True)
    gui.c_k.set(6)
    gui.c_r.set(6)
    gui.btn_calibrate.click()
    demo.wait()
    dialog = add_margin(demo.grab(gui.frm_fixed))
    demo.dialog.close()
    save(combine([dialog, add_margin(demo.grab(gui.frm_intrinsics))], 2), "fixed")
    demo.close()

    # cameras with different directions
    demo = Demo((1200, 900))
    demo.start("stereo_radon_converging")
    demo.dialog.close()
    demo.calibrate()
    demo.dialog.close()
    demo.gui.scene_range.set("0.5 m")
    demo.show(5, 3)
    save(demo.grab(demo.gui.tabs), "view3d")
    demo.close()

    # partially visible target
    demo = Demo((1100, 800))
    gui = demo.gui
    import generate_examples as ge

    demo.configure("radon_partial_1280x720")
    gui.set_session_folder(0, example_folders("radon_partial_1280x720")[0])
    gui.target_dots = set(ge.RADON_MARKERS)
    gui.check_errors_and_plot()
    demo.wait()
    dialog = add_margin(demo.grab(gui.frm_images))
    demo.start("radon_partial_1280x720")
    demo.dialog.close()
    demo.show(1, 3)
    save(combine([dialog, demo.grab(gui.tabs)], 2), "partial")
    demo.close()


class Recorder:
    """Collects the frames of the animation: window, dialog, mouse and explanation."""

    CAPTION = 44

    def __init__(self, demo):
        self.demo = demo
        self.frames = []
        self.durations = []
        self.caption = ""
        self.mouse = None

    def picture(self):
        """Return the current state of the window and the position of the dialog in it."""
        from PIL import Image

        window = self.demo.grab(self.demo.window)
        result = Image.new("RGB", (window.width, window.height + self.CAPTION), BAR)
        result.paste(window, (0, 0))
        dialog = self.demo.dialog
        offset = (0, 0)
        if dialog.isVisible():
            image = self.demo.picture_of_dialog()
            offset = (
                (window.width - image.width) // 2,
                max((window.height - image.height) // 2, 0),
            )
            result.paste(image, offset)
        return result, offset

    def add(self, duration):
        """Add the current state, the duration is in ms."""
        from PIL import ImageDraw

        image, _ = self.picture()
        draw = ImageDraw.Draw(image)
        position = (image.width / 2, image.height - self.CAPTION / 2)
        draw.text(position, self.caption, "white", text_font(17, True), "mm")
        if self.mouse:
            x, y = self.mouse
            arrow = [(0, 0), (0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12)]
            draw.polygon([(x + a, y + b) for a, b in arrow], "black", "white")
        self.frames.append(image)
        self.durations.append(duration)

    def move(self, widget, position=None):
        """Move the mouse to a widget of the window or dialog."""
        from PySide6.QtCore import QPoint

        dialog = self.demo.dialog
        inside = dialog.isVisible() and dialog.isAncestorOf(widget)
        parent = dialog if inside else self.demo.window
        point = widget.mapTo(parent, position or QPoint(widget.width() // 2, widget.height() // 2))
        x, y = point.x(), point.y()
        if inside:
            _, (left, top) = self.picture()
            x, y = x + left + 1, y + top + 26
        start = self.mouse or (self.demo.window.width() // 2, self.demo.window.height() // 2)
        steps = 5
        for i in range(1, steps + 1):
            self.mouse = tuple(round(a + (b - a) * i / steps) for a, b in zip(start, (x, y)))
            self.add(60)
        self.add(350)

    def save(self, path):
        from PIL import Image

        # the same colors for all frames, otherwise unchanged areas would flicker
        samples = self.frames[:: max(len(self.frames) // 12, 1)]
        size = (400, 300)
        overview = Image.new("RGB", (size[0], size[1] * len(samples)))
        for i, frame in enumerate(samples):
            overview.paste(frame.resize(size, Image.Resampling.NEAREST), (0, i * size[1]))
        palette = overview.quantize(160)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=self.durations,
            loop=0,
            optimize=True,
        )
        print(path, len(frames), "frames", sum(self.durations) / 1000, "s", os.path.getsize(path))


def create_animation():
    """Record a calibration from the start to the export."""
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLineEdit, QPushButton

    dataset = "chessboard_640x480"
    folder = example_folders(dataset)[0]
    demo = Demo((1000, 740))
    gui = demo.gui
    record = Recorder(demo)

    def button(text):
        return next(b for b in demo.dialog.findChildren(QPushButton) if b.text() == text)

    def entry(variable):
        return next(
            e
            for e in demo.dialog.findChildren(QLineEdit)
            if getattr(e, "variable", None) is variable
        )

    def enter(variable, text):
        widget = entry(variable)
        record.move(widget)
        widget.selectAll()
        for character in text:
            QTest.keyClicks(widget, character)
            record.add(150)

    def tool(action):
        record.move(gui.toolbar.widgetForAction(action))

    demo.dialog.close()
    record.caption = "1. Start a new session"
    record.add(1200)
    tool(gui.act_new)
    gui.act_new.trigger()
    demo.wait()
    record.add(1000)
    record.caption = "2. Select the folder with the images"
    record.move(gui.folder_rows[0][0])
    demo.choose(folders=[folder])
    gui.folder_rows[0][0].click()
    demo.wait()
    record.add(1200)
    record.caption = "3. Detect the target from these images"
    record.move(gui.btn_detect)
    gui.btn_detect.click()
    demo.wait()
    record.add(1500)
    record.caption = "4. Enter the distance of the features and start"
    enter(gui.feature_distance, "50")
    record.add(700)
    record.move(gui.btn_start)

    # show some steps of the import
    update = gui.update_popup
    steps = []

    def update_and_record(*args, **kwargs):
        result = update(*args, **kwargs)
        steps.append(1)
        record.add(150)
        return result

    gui.update_popup = update_and_record
    gui.btn_start.click()
    gui.update_popup = update
    record.add(1000)
    record.move(button("Close"))
    demo.dialog.close()
    demo.wait()
    record.caption = "5. Check the detected features"
    gui.act_views[1].trigger()
    for i in (0, 3, 6):
        gui.updateSelectionperclick(i + 1, 0)
        demo.wait()
        item = gui.listbox.visualItemRect(gui.listbox.item(i)).center()
        record.move(gui.listbox.viewport(), QPoint(30, item.y()))
        record.add(500)
    record.caption = "6. Check that the images cover the whole field of view"
    record.move(gui.tabs.tabBar(), gui.tabs.tabBar().tabRect(2).center())
    gui.act_views[2].trigger()
    demo.wait()
    record.add(1800)
    record.caption = "7. Calibrate with several groups of images"
    tool(gui.act_run)
    gui.act_run.trigger()
    demo.wait()
    record.add(800)
    enter(gui.c_k, "10")
    enter(gui.c_r, "6")
    record.move(gui.btn_calibrate)
    gui.btn_calibrate.click()
    demo.wait()
    record.add(1500)
    record.move(button("Close"))
    demo.dialog.close()
    demo.wait()
    record.caption = "8. Compare the features with their projection and check the errors"
    record.move(gui.tabs.tabBar(), gui.tabs.tabBar().tabRect(3).center())
    gui.act_views[3].trigger()
    demo.wait()
    record.add(1500)
    record.move(gui.frm_results.viewport())
    record.add(2000)
    record.caption = "9. Check the positions of the targets in the 3D view"
    record.move(gui.tabs.tabBar(), gui.tabs.tabBar().tabRect(5).center())
    gui.act_views[5].trigger()
    demo.wait()
    record.add(1000)
    record.mouse = None
    elevation, azimuth = gui.scene.axes.elev, gui.scene.axes.azim
    for i in range(1, 25):
        # there and back again
        angle = 60 * (1 - abs(i / 12 - 1))
        gui.scene.axes.view_init(elevation, azimuth + angle)
        gui.scene.canvas.draw()
        record.add(120)
    record.add(1000)
    record.caption = "10. Export a report with the results"
    tool(gui.act_export_report)
    record.add(2500)
    demo.close()
    record.save(ANIMATION)


STYLE = """
@page { size: A4; margin: 22mm 22mm 20mm 22mm;
  @bottom-center { content: counter(page); font: 9pt sans-serif; color: #555; } }
@page :first { @bottom-center { content: none; } }
body { font: 10.5pt/1.45 "DejaVu Sans", sans-serif; font-size: 9.5pt; }
h1 { font-size: 24pt; margin: 40mm 0 10mm; text-align: center; }
h2 { font-size: 15pt; margin: 9mm 0 3mm; border-bottom: 1px solid #999; padding-bottom: 1mm; }
h3 { font-size: 11.5pt; margin: 6mm 0 2mm; }
h2, h3 { break-after: avoid; }
a { color: #1a5a8a; text-decoration: none; }
.title { text-align: center; }
.title img { width: 60mm; margin-top: 15mm; }
.toc { break-before: page; break-after: page; }
.toc ul { list-style: none; padding-left: 6mm; }
.toc > ul { padding-left: 0; }
.toc a::after { content: leader(".") target-counter(attr(href), page); }
figure { margin: 5mm 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 120mm; image-resolution: 130dpi; }
figcaption { font-size: 8.5pt; color: #444; margin-top: 1.5mm; }
table { border-collapse: collapse; width: 100%; margin: 3mm 0; font-size: 8.8pt; }
th, td { border: 1px solid #bbb; padding: 1.2mm 2mm; text-align: left; vertical-align: top; }
th { background: #eee; }
tr { break-inside: avoid; }
code { font: 8.8pt "DejaVu Sans Mono", monospace; background: #f1f1f1; padding: 0 1mm; }
pre { background: #f1f1f1; padding: 3mm; break-inside: avoid; }
pre code { padding: 0; font-size: 8.3pt; }
.equation { text-align: center; margin: 4mm 0; break-inside: avoid; }
"""


def draw_formula(formula, size):
    """Return an image tag for a LaTeX formula, drawn by matplotlib."""
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties

    buffer = io.BytesIO()
    properties = FontProperties(family="DejaVu Sans", size=size)
    depth = mathtext.math_to_image("$%s$" % formula, buffer, prop=properties, format="svg", dpi=72)
    data = base64.b64encode(buffer.getvalue()).decode()
    return '<img src="data:image/svg+xml;base64,%s" style="vertical-align: %.2fpt">' % (
        data,
        -depth,
    )


def create_pdf():
    """Convert the manual from Markdown to PDF."""
    # not installed in the environment of the toolbox
    import markdown  # ty: ignore[import-not-found]
    import weasyprint  # ty: ignore[import-not-found]

    with open(os.path.join(DOCS, "UserManual.md"), encoding="utf-8") as f:
        text = f.read()
    # Formulas are replaced after the conversion, as they contain characters used by Markdown.
    # Code can contain a dollar sign.
    formulas = []

    def keep(match):
        if match[1] is not None:
            formulas.append('<div class="equation">%s</div>' % draw_formula(match[1], 11))
        elif match[2] is not None:
            formulas.append(draw_formula(match[2], 9.5))
        else:
            return match[0]
        return "FORMULA%dEND" % (len(formulas) - 1)

    text = re.sub(r"```.*?```|`[^`\n]+`|\$\$(.+?)\$\$|\$([^$\n]+)\$", keep, text, flags=re.S)
    converter = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc"],
        extension_configs={"toc": {"toc_depth": "2-3"}},
    )
    body = converter.convert(text)
    body = re.sub(r"(?:<p>)?FORMULA(\d+)END(?:</p>)?", lambda m: formulas[int(m[1])], body)
    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>',
        r'<figure><img src="\2"><figcaption>\1</figcaption></figure>',
        body,
    )
    body = re.sub(r"&lt;(https?://[^&]+)&gt;", r'<a href="\1">\1</a>', body)
    # title page, table of contents and the sections
    title, sections = body.split("<h2", 1)
    toc = getattr(converter, "toc")
    html = (
        '<html lang="en"><head><title>MRT Camera Calibration Toolbox</title>'
        '<style>%s</style></head><body><div class="title">%s<img src="MRT-Logo.png"></div>'
        '<h2 class="toc-title" style="break-before: page">Contents</h2>%s<h2%s</body></html>'
        % (
            STYLE,
            title,
            toc.replace('class="toc"', 'class="toc" style="break-before: auto"'),
            sections,
        )
    )
    path = os.path.join(DOCS, "UserManual.pdf")
    weasyprint.HTML(string=html, base_url=DOCS + os.sep).write_pdf(path)
    print(path, os.path.getsize(path))


def main():
    targets = sys.argv[1:] or ["images", "pdf"]
    if "images" in targets:
        create_images()
        create_animation()
    if "pdf" in targets:
        create_pdf()


if __name__ == "__main__":
    main()
