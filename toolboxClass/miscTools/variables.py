"""Values which inform the GUI about changes."""

from PySide6.QtCore import QObject, Signal


class Variable(QObject):
    """Value shown or edited by widgets, emits changed after every call of set()."""

    changed = Signal()

    def __init__(self, value=""):
        super().__init__()
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value
        self.changed.emit()

    def text(self):
        """Return the text for widgets, it can be an invalid number."""
        return str(self._value)


class IntVariable(Variable):
    """Integer, get() raises a ValueError when the entered text is no number."""

    def __init__(self, value=0):
        super().__init__(value)

    def get(self):
        return int(self._value)


class FloatVariable(Variable):
    """Float, get() raises a ValueError when the entered text is no number."""

    def __init__(self, value=0.0):
        super().__init__(value)

    def get(self):
        return float(self._value)
