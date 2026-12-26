"""Scaling of the GUI for screens with a high resolution."""

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

# the GUI was designed for this screen size and resolution
REFERENCE_WIDTH = 1920
REFERENCE_HEIGHT = 1080
REFERENCE_DPI = 96
SCROLLBAR_WIDTH = 14
CHECKBOX_SIZE = 14

# font of the system, before it was scaled the first time
system_font = None


def automatic_scaling(width, height):
    """Return the scaling for a screen size in pixels, never below 1."""
    return max(1.0, min(width / REFERENCE_WIDTH, height / REFERENCE_HEIGHT))


def scaled_font(font, factor):
    """Return a copy of the font with another size."""
    font = QFont(font)
    # the size is defined either in points or in pixels
    if font.pointSizeF() > 0:
        font.setPointSizeF(font.pointSizeF() * factor)
    else:
        font.setPixelSize(max(round(font.pixelSize() * factor), 1))
    return font


def apply_scaling(master, scaling, keep_larger_fonts=False):
    """Scale fonts and widgets, has to be called before creating widgets.

    Args:
        master: Main window.
        scaling: Factor compared to a screen with 96 dpi.
        keep_larger_fonts: Keep the font scaling of the system if it is larger.
    """
    global system_font
    if system_font is None:
        system_font = QApplication.font()
    # already included in the size of the font, macOS always uses 72 dpi
    system_scaling = max(master.logicalDpiY() / REFERENCE_DPI, 1)
    factor = scaling / system_scaling
    if keep_larger_fonts:
        factor = max(factor, 1)
    QApplication.setFont(scaled_font(system_font, factor))

    if scaling != 1:
        # also used by the popups of the main window
        master.setStyleSheet(
            "QCheckBox::indicator {{ width: {0}px; height: {0}px; }}"
            "QScrollBar:vertical {{ width: {1}px; }}"
            "QScrollBar:horizontal {{ height: {1}px; }}".format(
                round(CHECKBOX_SIZE * scaling), round(SCROLLBAR_WIDTH * scaling)
            )
        )
