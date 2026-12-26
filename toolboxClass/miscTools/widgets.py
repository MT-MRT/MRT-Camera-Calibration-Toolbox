"""Widgets used by the main window and the popups."""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import QItemSelectionModel, QRegularExpression, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QRegularExpressionValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QStyle,
    QWidget,
)

from toolboxClass.miscTools.scaling import scaled_font

# allowed texts of entries
INTEGER = "[0-9]*"
FLOAT = r"([0-9]+(\.[0-9]*)?)?"
# rotation of the mouse wheel for one step
WHEEL_STEP = 120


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


class ImageList(QListWidget):
    """List of the images, several of them can be selected."""

    # the user clicked on the list or changed the selection
    selected = Signal()

    def __init__(self):
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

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

    def __init__(self, figure, min_height):
        super().__init__(figure)
        # The size hint of matplotlib is the current size, the size of the charts
        # would depend on the previous sizes of the window.
        self.size_hint = QSize(*self.get_width_height())
        self.setMinimumHeight(min_height)

    def sizeHint(self):
        return self.size_hint


# drawing of the target


class PatternCanvas(QGraphicsView):
    """White area with a fixed size to draw lines and ovals."""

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

    def clear(self):
        self.pattern_scene.clear()

    def add_line(self, x0, y0, x1, y1):
        self.pattern_scene.addLine(x0, y0, x1, y1, QPen(QColor("black")))

    def add_oval(self, x0, y0, x1, y1, color):
        """Draw an oval inside of a box, always above the lines."""
        pen, brush = QPen(QColor("black")), QBrush(QColor(color))
        self.pattern_scene.addEllipse(x0, y0, x1 - x0, y1 - y0, pen, brush).setZValue(1)
