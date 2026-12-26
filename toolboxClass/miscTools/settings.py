"""Settings of the user, kept between two starts of the toolbox."""

from PySide6.QtCore import QSettings

LANGUAGES = {"en": "English", "de": "Deutsch"}


def open_settings():
    return QSettings(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        "MRT",
        "Camera Calibration Toolbox",
    )


def load_settings():
    """Return language and scaling, None for values which are missing or invalid."""
    settings = open_settings()
    language = settings.value("language")
    if language not in LANGUAGES:
        language = None
    try:
        scaling = float(str(settings.value("scaling")))
        if not 0.5 <= scaling <= 10:
            scaling = None
    except ValueError:
        scaling = None
    return language, scaling


def save_settings(language, scaling):
    """Save the settings, scaling is None to adapt the GUI to the screen."""
    settings = open_settings()
    settings.setValue("language", language)
    if scaling is None:
        settings.remove("scaling")
    else:
        settings.setValue("scaling", scaling)
    settings.sync()
