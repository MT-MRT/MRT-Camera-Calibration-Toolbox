"""Light and dark theme, the default is the one of the system."""

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication

THEMES = ("system", "light", "dark")

# window, text fields, text, buttons, selection and links
COLORS = {
    "light": ("#efefef", "#ffffff", "#000000", "#efefef", "#308cc6", "#0000ff"),
    "dark": ("#2b2b2e", "#45454b", "#e6e6e6", "#3a3a3d", "#2a6ea5", "#6cb4ee"),
}

# style of the system, before it was changed the first time
system_style = None


def create_palette(theme):
    """Return the colors of the light or dark theme."""
    window, base, text, button, selection, link = [QColor(c) for c in COLORS[theme]]
    palette = QPalette(button, window)
    role = QPalette.ColorRole
    for r, color in (
        (role.Base, base),
        (role.AlternateBase, window),
        (role.ToolTipBase, base),
        (role.Highlight, selection),
        (role.HighlightedText, QColor("white")),
        (role.Link, link),
        (role.LinkVisited, link),
    ):
        palette.setColor(r, color)
    disabled = QColor(text)
    disabled.setAlpha(110)
    for r in (role.WindowText, role.Text, role.ButtonText, role.ToolTipText):
        palette.setColor(r, text)
        palette.setColor(QPalette.ColorGroup.Disabled, r, disabled)
    palette.setColor(role.PlaceholderText, disabled)
    return palette


def apply_theme(theme):
    """Use a theme for all windows, "system" for the one of the desktop."""
    global system_style
    if system_style is None:
        system_style = QApplication.style().objectName()
    # also changes the title bars and dialogs of the system, since Qt 6.8
    hints = QGuiApplication.styleHints()
    if hasattr(hints, "setColorScheme"):
        schemes = {"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}
        hints.setColorScheme(schemes.get(theme, Qt.ColorScheme.Unknown))
    if theme in COLORS:
        # the styles of some systems ignore the palette
        QApplication.setStyle("Fusion")
        QApplication.setPalette(create_palette(theme))
    else:
        QApplication.setStyle(system_style)
        QApplication.setPalette(QPalette())


def is_dark():
    return background_color().lightness() < 128


def background_color():
    return QApplication.palette().color(QPalette.ColorRole.Window)


def text_color():
    return QApplication.palette().color(QPalette.ColorRole.WindowText)


def highlight_color():
    """Return the name of the color for standard deviations and selected bars."""
    return "#ff7aa8" if is_dark() else "#9a1046"


def fixed_color():
    """Return the name of the color for parameters which were not calibrated."""
    return "#5fd3b0" if is_dark() else "#00705a"


def style_axes(axes):
    """Use the colors of the theme for a chart."""
    text = text_color().name()
    axes.figure.set_facecolor(background_color().name())
    axes.set_facecolor(QApplication.palette().color(QPalette.ColorRole.Base).name())
    axes.tick_params(colors=text)
    for label in (axes.xaxis.label, axes.yaxis.label, axes.title):
        label.set_color(text)
    for spine in axes.spines.values():
        spine.set_color(text)


class ThemeWatcher(QObject):
    """Calls a function once after the colors were changed by the user or the system."""

    def __init__(self, window, command):
        super().__init__(window)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(0)
        self.timer.timeout.connect(command)
        window.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            self.timer.start()
        return False
