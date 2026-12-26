"""Pages of a PDF document with texts, tables and charts below each other."""

import matplotlib
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import text_to_path

# A4 in points, all lengths are in points from the upper left corner
WIDTH, HEIGHT = 595, 842
MARGIN = 45
BOTTOM = HEIGHT - 50
POINTS_PER_INCH = 72
TEXT_SIZE = 8.5
ROW_HEIGHT = 13
TEXT_COLOR = "#202020"
LIGHT_COLOR = "#666666"
LINE_COLOR = "#b0b0b0"
TITLE_COLOR = "#2f6f9f"


def plain(text):
    """Return the text without the meaning of $, which starts a formula in matplotlib."""
    return str(text).replace("$", r"\$")


def text_width(text, size=TEXT_SIZE, weight="normal"):
    font = FontProperties(size=size, weight=weight)
    return text_to_path.get_text_width_height_descent(str(text), font, False)[0]


def shorten(text, width, size=TEXT_SIZE):
    """Remove the middle of a text which is too long, e.g. of a file name."""
    text = str(text)
    if text_width(text, size) <= width:
        return text
    n = len(text)
    while n > 2 and text_width(text[: n // 2] + "\u2026" + text[-(n // 2) :], size) > width:
        n -= 1
    return text[: n // 2] + "\u2026" + text[-(n // 2) :]


def wrap(text, width, size=TEXT_SIZE):
    """Split a text into lines."""
    lines = [""]
    for word in text.split():
        line = (lines[-1] + " " + word).strip()
        if lines[-1] and text_width(line, size) > width:
            lines.append(word)
        else:
            lines[-1] = line
    return lines


class Document:
    """Adds content from top to bottom and starts new pages."""

    def __init__(self, title, program):
        """Start the first page, title and program are written below each page."""
        self.title = title
        self.program = program
        self.pages = []
        self.y = BOTTOM
        self.new_page()

    def new_page(self):
        self.page = Figure(figsize=(WIDTH / POINTS_PER_INCH, HEIGHT / POINTS_PER_INCH))
        self.pages.append(self.page)
        self.y = MARGIN

    def reserve(self, height):
        """Start a new page when there is not enough space."""
        if self.y + height > BOTTOM:
            self.new_page()

    def write(self, x, y, text, size=TEXT_SIZE, color=TEXT_COLOR, page=None, **style):
        """Write one line, y is its baseline."""
        page = page or self.page
        page.text(x / WIDTH, 1 - y / HEIGHT, plain(text), size=size, color=color, **style)

    def line(self, y, x0=MARGIN, x1=WIDTH - MARGIN, color=LINE_COLOR, width=0.6):
        self.page.add_artist(
            Line2D([x0 / WIDTH, x1 / WIDTH], [1 - y / HEIGHT] * 2, color=color, linewidth=width)
        )

    def heading(self, text, needed=60):
        """Write a heading, on a new page without space for the needed content below."""
        self.reserve(30 + needed)
        if self.y > MARGIN:
            self.y += 12
        self.y += 12
        self.write(MARGIN, self.y, text, size=12, color=TITLE_COLOR, weight="bold")
        self.y += 5
        self.line(self.y, color=TITLE_COLOR, width=0.8)
        self.y += 8

    def text(self, text, color=LIGHT_COLOR, size=TEXT_SIZE):
        """Write a paragraph."""
        for line in wrap(text, WIDTH - 2 * MARGIN, size):
            self.reserve(size + 3)
            self.y += size + 3
            self.write(MARGIN, self.y - 2, line, size=size, color=color)
        self.y += 4

    def notice(self, lines):
        """Write texts in a colored box."""
        width = WIDTH - 2 * MARGIN - 16
        lines = [line for text in lines for line in wrap(text, width)]
        height = len(lines) * ROW_HEIGHT + 8
        self.reserve(height)
        self.page.add_artist(
            Rectangle(
                (MARGIN / WIDTH, 1 - (self.y + height) / HEIGHT),
                1 - 2 * MARGIN / WIDTH,
                height / HEIGHT,
                facecolor="#fdf1dc",
                edgecolor="#e08a2c",
                linewidth=0.8,
            )
        )
        for i, line in enumerate(lines):
            self.write(MARGIN + 8, self.y + 13 + i * ROW_HEIGHT, line)
        self.y += height + 8

    def table(self, rows, widths, header=None, colors=None, bold=(), align=None):
        """Write a table, the header is repeated on each page.

        Args:
            rows: Texts of all cells.
            widths: Width of the columns.
            header: Texts of the header.
            colors: Dictionary with the color of cells (row, column).
            bold: Indices of the rows with bold text.
            align: Alignment of the columns, by default all except the first one are right.
        """
        colors = colors or {}
        align = align or ["left"] + ["right"] * (len(widths) - 1)

        def write_row(texts, row=None, color=TEXT_COLOR, weight="normal"):
            self.y += ROW_HEIGHT
            x = MARGIN
            for column, (text, width) in enumerate(zip(texts, widths)):
                self.write(
                    x + width - 4 if align[column] == "right" else x,
                    self.y - 3.5,
                    shorten(text, width - 6),
                    color=colors.get((row, column), color),
                    ha=align[column],
                    weight=weight,
                )
                x += width

        def write_header():
            if header:
                write_row(header, color=LIGHT_COLOR, weight="bold")
                self.line(self.y, x1=MARGIN + sum(widths))
                self.y += 2

        self.reserve(3 * ROW_HEIGHT)
        write_header()
        for i, row in enumerate(rows):
            if self.y + ROW_HEIGHT > BOTTOM:
                self.new_page()
                write_header()
            write_row(row, i, weight="bold" if i in bold else "normal")
        self.y += 6

    def axes(self, height, n_columns=1, margins=(34, 18, 8, 28), **options):
        """Add charts side by side.

        Args:
            height: Height with title and labels.
            n_columns: Number of charts.
            margins: Space for the labels: left, top, right, bottom.
            options: Passed to matplotlib.

        Returns:
            list: Axes of the charts.
        """
        self.reserve(height)
        left, top, right, bottom = margins
        width = (WIDTH - 2 * MARGIN) / n_columns
        result = []
        for i in range(n_columns):
            box = (
                (MARGIN + i * width + left) / WIDTH,
                1 - (self.y + height - bottom) / HEIGHT,
                (width - left - right) / WIDTH,
                (height - top - bottom) / HEIGHT,
            )
            result.append(self.page.add_axes(box, **options))
        self.y += height
        return result

    def finish(self):
        """Write the footer of all pages, the number of pages is not known before."""
        footer = "%s  \u00b7  %s" % (self.program, self.title)
        style = {"size": 7, "color": LIGHT_COLOR}
        for i, page in enumerate(self.pages):
            number = "%d / %d" % (i + 1, len(self.pages))
            self.write(MARGIN, HEIGHT - 28, footer, page=page, **style)
            self.write(WIDTH - MARGIN, HEIGHT - 28, number, page=page, ha="right", **style)

    def save(self, file):
        """Write all pages to a PDF file."""
        # fonts which can be searched and copied
        with (
            matplotlib.rc_context({"pdf.fonttype": 42}),
            PdfPages(file, metadata={"Title": self.title, "Creator": self.program}) as pdf,
        ):
            for page in self.pages:
                pdf.savefig(page)
