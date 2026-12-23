"""Scaling of the GUI for screens with a high resolution."""
from tkinter import font, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# the GUI was designed for this screen size and resolution
REFERENCE_WIDTH = 1920
REFERENCE_HEIGHT = 1080
REFERENCE_DPI = 96
SCROLLBAR_WIDTH = 11
ARROW_SIZE = 12
CHECKBOX_SIZE = 10


class FigureCanvas(FigureCanvasTkAgg):
    """Canvas for figures which already use the dpi of the scaled GUI."""

    def _update_device_pixel_ratio(self, event=None):
        """Do nothing, newer matplotlib versions would scale a second time."""


def automatic_scaling(width, height):
    """Return the scaling for a screen size in pixels, never below 1."""
    return max(1.0, min(width / REFERENCE_WIDTH, height / REFERENCE_HEIGHT))


def apply_scaling(master, scaling, keep_larger_fonts=False):
    """Scale fonts and widgets, has to be called before creating widgets.

    Args:
        master: Main window.
        scaling: Factor compared to a screen with 96 dpi.
        keep_larger_fonts: Keep the font scaling of the system if it is larger.
    """
    old = float(master.tk.call('tk', 'scaling'))
    new = scaling * REFERENCE_DPI / 72
    if keep_larger_fonts:
        new = max(old, new)
    master.tk.call('tk', 'scaling', new)
    # existing fonts only use the new scaling after they are configured again
    for name in font.names(master):
        f = font.Font(master, name=name, exists=True)
        size = f.cget('size')
        # negative sizes are pixels and not scaled by tk
        f.configure(size=round(size * new / old) if size < 0 else size)

    if scaling != 1:
        master.option_add('*Scrollbar.width', round(SCROLLBAR_WIDTH * scaling))
        style = ttk.Style(master)
        style.configure('TCombobox', arrowsize=round(ARROW_SIZE * scaling))
        # tk 9.0 ignores this option and scales the checkboxes itself
        style.configure('TCheckbutton',
                        indicatordiameter=round(CHECKBOX_SIZE * scaling))
