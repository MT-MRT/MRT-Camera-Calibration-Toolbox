"""Widgets used by the main window and the popups."""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import QItemSelectionModel, QRegularExpression, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
    QRegularExpressionValidator,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QWidget,
)

from toolboxClass.miscTools.scaling import scaled_font
from toolboxClass.miscTools.theme import fixed_color, highlight_color, is_dark
from toolboxClass.miscTools.variables import Variable

# allowed texts of entries
INTEGER = "[0-9]*"
FLOAT = r"([0-9]+(\.[0-9]*)?)?"
SIGNED_FLOAT = r"-?([0-9]+(\.[0-9]*)?(e-?[0-9]*)?)?"
# rotation of the mouse wheel for one step
WHEEL_STEP = 120
# font size of the titles above the parameters compared to the parameters
TITLE_FONT = 1.2
# reserves space for the parameters
WIDEST_NUMBER = "-0000.000"


# widgets linked to a variable


class VariableLabel(QLabel):
    """Label showing a variable."""

    def __init__(self, variable):
        super().__init__(variable.text())
        self.variable = variable
        variable.changed.connect(self.refresh)

    def refresh(self):
        self.setText(self.variable.text())


class VariableEntry(QLineEdit):
    """Entry for a variable, only accepts texts matching the pattern."""

    def __init__(self, variable, pattern):
        super().__init__(variable.text())
        self.variable = variable
        self.setValidator(QRegularExpressionValidator(QRegularExpression(pattern), self))
        self.textEdited.connect(variable.set)
        variable.changed.connect(self.refresh)

    def refresh(self):
        # setting the same text would move the cursor
        if self.text() != self.variable.text():
            self.setText(self.variable.text())


class VariableCheckBox(QCheckBox):
    """Checkbox for a boolean variable."""

    def __init__(self, variable):
        super().__init__()
        self.variable = variable
        self.setChecked(variable.get())
        self.clicked.connect(variable.set)
        variable.changed.connect(self.refresh)

    def refresh(self):
        self.setChecked(self.variable.get())


class VariableRadioButton(QRadioButton):
    """One of several values for a variable."""

    def __init__(self, text, variable, value):
        super().__init__(text)
        self.variable = variable
        self.value = value
        self.refresh()
        self.clicked.connect(lambda: variable.set(value))
        variable.changed.connect(self.refresh)

    def refresh(self):
        if self.variable.get() == self.value:
            self.setChecked(True)


class VariableComboBox(QComboBox):
    """Selection of a text for a variable."""

    def __init__(self, variable, texts=()):
        super().__init__()
        self.variable = variable
        self.set_texts(texts)
        self.textActivated.connect(variable.set)
        variable.changed.connect(self.refresh)

    def set_texts(self, texts):
        self.clear()
        self.addItems([str(t) for t in texts])
        self.refresh()

    def refresh(self):
        self.setCurrentText(self.variable.text())


# labels and buttons


def small_label(factor, color=None):
    """Return an empty label with a font smaller than the default one."""
    label = QLabel()
    label.setFont(scaled_font(QApplication.font(), factor))
    set_text(label, "", color)
    return label


def set_text(label, text, color=None):
    """Set the text and its color, without color the default one is used."""
    label.setText(text)
    if is_dark():
        color = {"red": "#ff7b72", "green": "#6fcf7c"}.get(color, color)
    label.setStyleSheet("color: %s;" % color if color else "")


class IconLabel(QFrame):
    """Text with an icon of the system on its left side."""

    def __init__(self):
        super().__init__()
        self.icon = QLabel()
        self.label = QLabel()
        layout = QHBoxLayout(self)
        layout.addWidget(self.icon)
        layout.addWidget(self.label, 1)
        self.hide()

    def show_message(self, icon, text, style=""):
        size = 2 * self.fontMetrics().height()
        self.icon.setPixmap(self.style().standardIcon(icon).pixmap(size, size))
        self.label.setText(text)
        self.setStyleSheet(style)
        self.show()

    def show_warning(self, text, style=""):
        self.show_message(QStyle.StandardPixmap.SP_MessageBoxWarning, text, style)

    def show_error(self, text):
        self.show_message(QStyle.StandardPixmap.SP_MessageBoxCritical, text)

    def clear(self):
        self.label.setText("")
        self.hide()


def push_button(text, command):
    """Return a button calling a function without arguments."""
    button = QPushButton(text)
    # otherwise the first button of a popup is clicked by the enter key
    button.setAutoDefault(False)
    button.clicked.connect(lambda: command())
    return button


# main window


class ParameterTable(QWidget):
    """Table with calculated parameters, its sections are separated by lines."""

    def __init__(self, font, space, highlighted=(), separated=()):
        """Create an empty table.

        Args:
            font: Font of the parameters, also used for the headings.
            space: Space between the sections in pixels.
            highlighted: Columns with another color.
            separated: Columns with a larger space on the left side.
        """
        super().__init__()
        self.space = space
        self.highlighted = highlighted
        self.separated = separated
        self.normal_font = font
        self.bold_font = QFont(font)
        self.bold_font.setBold(True)
        self.row = 0
        # widgets of each column, without the ones of the complete width
        self.columns = {}
        # variables with fixed values and the notes explaining them
        self.fixed = set()
        self.notes = []
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(space)
        self.grid.setVerticalSpacing(2 * space // 3)

    def add_title(self, text, column, n_columns):
        """Add a large text above some columns, all titles are in the first row."""
        label = QLabel(text)
        label.setFont(scaled_font(self.bold_font, TITLE_FONT))
        # above the last one of its columns, like the numbers
        alignment = Qt.AlignmentFlag.AlignRight if column else Qt.AlignmentFlag.AlignLeft
        self.grid.addWidget(label, 0, column, 1, n_columns, alignment)
        self.columns.setdefault(column, []).append(label)
        self.row = 1

    def add_heading(self, text):
        """Start a new section."""
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        line.setFixedHeight(2 * self.space)
        label = QLabel(text)
        label.setFont(self.bold_font)
        self.grid.addWidget(line, self.row, 0, 1, -1)
        self.grid.addWidget(label, self.row + 1, 0, 1, -1)
        self.row += 2

    def add_row(self, cells, bold=False):
        """Add a row of names, variables and empty texts, the first name uses empty cells."""
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for column, content in enumerate(cells):
            if isinstance(content, Variable):
                # the same decimals and right aligned, to compare the numbers
                label = VariableLabel(content)
                # keep the size of the table when results are shown
                width = QFontMetrics(self.normal_font).horizontalAdvance(WIDEST_NUMBER)
                if column in self.separated:
                    width += 2 * self.space
                label.setMinimumWidth(width)
                label.setAlignment(right)
            elif content:
                label = QLabel(content)
                if bold:
                    label.setAlignment(right)
            else:
                continue
            label.setFont(self.bold_font if bold else self.normal_font)
            span = 1
            if column == 0:
                while span < len(cells) and cells[span] == "":
                    span += 1
            self.grid.addWidget(label, self.row, column, 1, span)
            self.columns.setdefault(column, []).append(label)
        self.row += 1
        self.update_colors()

    def add_note(self, text):
        """Add a text about the fixed values, only visible when there are some."""
        label = QLabel(text)
        label.setFont(self.normal_font)
        label.hide()
        self.grid.addWidget(label, self.row, 0, 1, -1)
        self.notes.append(label)
        self.row += 1
        return label

    def set_fixed(self, variables):
        """Mark the variables with fixed values, all other ones are not marked."""
        self.fixed = set(variables)
        for label in self.notes:
            label.setVisible(bool(self.fixed))
        self.update_colors()

    def update_colors(self):
        """Use the colors of the theme."""
        for label in self.notes:
            label.setStyleSheet("color: %s;" % fixed_color())
        for column, labels in self.columns.items():
            for label in labels:
                if getattr(label, "variable", None) in self.fixed:
                    label.setStyleSheet("color: %s;" % fixed_color())
                elif column in self.highlighted:
                    label.setStyleSheet("color: %s;" % highlight_color())
                else:
                    label.setStyleSheet("")

    def show_columns(self, columns, visible):
        for column in columns:
            for label in self.columns[column]:
                label.setVisible(visible)


class VerticalScrollArea(QScrollArea):
    """Shows the complete width of its content, only the height is scrolled."""

    def __init__(self, content):
        super().__init__()
        self.content = content
        self.setWidget(content)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.adjust_width()

    def adjust_width(self):
        """Has to be called after the content was changed."""
        # Qt updates its saved sizes later
        for widget in (*self.content.findChildren(ParameterTable), self.content):
            widget.layout().invalidate()
            widget.updateGeometry()
        width = self.content.minimumSizeHint().width() + 2 * self.frameWidth()
        self.setMinimumWidth(width + self.verticalScrollBar().sizeHint().width())

    def sizeHint(self):
        return QSize(self.minimumWidth(), self.content.sizeHint().height())


class ProportionalSplitter(QSplitter):
    """Two widgets above each other, they keep their proportion in a larger window."""

    def __init__(self, upper, lower, proportion):
        """Create the splitter, proportion is the part of the height for the upper widget."""
        super().__init__(Qt.Orientation.Vertical)
        self.proportion = proportion
        self.addWidget(upper)
        self.addWidget(lower)
        self.setChildrenCollapsible(False)
        self.splitterMoved.connect(self.save_proportion)

    def save_proportion(self):
        """Keep the proportion selected by the user."""
        upper, lower = self.sizes()
        self.proportion = upper / (upper + lower)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # QSplitter would keep a widget small after the window was small
        upper = round(self.height() * self.proportion)
        self.setSizes([upper, self.height() - upper])


class ImageList(QListWidget):
    """List of the images, several of them can be selected."""

    # the user clicked on the list or changed the selection
    selected = Signal()

    def __init__(self, width):
        super().__init__()
        self.preferred_width = width
        self.setMinimumWidth(width // 2)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

    def sizeHint(self):
        return QSize(self.preferred_width, super().sizeHint().height())

    def selected_rows(self):
        """Return the sorted indices of the selected images."""
        return sorted(i.row() for i in self.selectedIndexes())

    def select_only(self, row):
        """Select one image and make it visible, does not emit selected."""
        self.setCurrentRow(row, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    # The signals of Qt are also emitted by the program and before the current
    # row is changed, therefore the events of the user are used.

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        self.selected.emit()

    def mouseMoveEvent(self, event):
        self.emit_changes(super().mouseMoveEvent, event)

    def keyPressEvent(self, event):
        self.emit_changes(super().keyPressEvent, event)

    def emit_changes(self, handler, event):
        before = self.selected_rows(), self.currentRow()
        handler(event)
        if before != (self.selected_rows(), self.currentRow()):
            self.selected.emit()


class ImagePanel(QWidget):
    """Shows the visible part of an image."""

    clicked = Signal(float, float)
    # True for zooming in, position of the mouse
    scrolled = Signal(bool, float, float)
    resized = Signal()

    def __init__(self, width, height):
        super().__init__()
        self.size_hint = QSize(width, height)
        self.setMinimumSize(width // 2, height // 2)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.pixmap = None
        self.position = (0, 0)
        self.wheel_angle = 0

    def set_image(self, pixmap, position=(0, 0)):
        """Show the pixmap at the position of its upper left corner, None for no image."""
        self.pixmap = pixmap
        self.position = position
        self.update()

    def sizeHint(self):
        return self.size_hint

    def paintEvent(self, event):
        if self.pixmap is not None:
            painter = QPainter(self)
            painter.drawPixmap(*self.position, self.pixmap)
            painter.end()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(event.position().x(), event.position().y())

    def wheelEvent(self, event):
        # touchpads send many small steps
        self.wheel_angle += event.angleDelta().y()
        while abs(self.wheel_angle) >= WHEEL_STEP:
            zoom_in = self.wheel_angle > 0
            self.wheel_angle -= WHEEL_STEP if zoom_in else -WHEEL_STEP
            self.scrolled.emit(zoom_in, event.position().x(), event.position().y())


class ChartCanvas(FigureCanvasQTAgg):
    """Canvas for a chart, uses the available space."""

    def __init__(self, figure, min_width, min_height):
        super().__init__(figure)
        # The size hint of matplotlib is the current size, the size of the charts
        # would depend on the previous sizes of the window.
        self.size_hint = QSize(*self.get_width_height())
        self.setMinimumSize(min_width, min_height)

    def sizeHint(self):
        return self.size_hint


# drawing of the target


class PatternCanvas(QGraphicsView):
    """White area with a fixed size to draw squares and ovals."""

    # position of a click
    clicked = Signal(int, int)

    def __init__(self, width, height):
        super().__init__()
        self.pattern_scene = QGraphicsScene(0, 0, width, height, self)
        self.setScene(self.pattern_scene)
        self.setFixedSize(width, height)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setBackgroundBrush(QColor("white"))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setInteractive(False)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            position = event.position().toPoint()
            self.clicked.emit(position.x(), position.y())

    def clear(self):
        self.pattern_scene.clear()

    def add_square(self, x, y, size, dx=0, dy=0):
        """Draw a black square.

        Args:
            x, y: Upper left corner.
            size: Length of its sides.
            dx, dy: Direction of a round side: -1 for left or up, 1 for right or down.
        """
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        # the half on the other side of the round one
        x0, x1 = x + (size / 2 if dx < 0 else 0), x + (size / 2 if dx > 0 else size)
        y0, y1 = y + (size / 2 if dy < 0 else 0), y + (size / 2 if dy > 0 else size)
        path.addRect(x0, y0, x1 - x0, y1 - y0)
        if dx or dy:
            path.addEllipse(x, y, size, size)
        self.pattern_scene.addPath(path, QPen(Qt.PenStyle.NoPen), QBrush(QColor("black")))

    def add_oval(self, x0, y0, x1, y1, color):
        """Draw an oval inside of a box, always above the squares."""
        pen, brush = QPen(QColor("black")), QBrush(QColor(color))
        self.pattern_scene.addEllipse(x0, y0, x1 - x0, y1 - y0, pen, brush).setZValue(1)
