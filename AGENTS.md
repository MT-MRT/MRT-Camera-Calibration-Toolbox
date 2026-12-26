# MRT Camera Calibration Toolbox - Agent Guidelines

## Project Overview

Python-based GUI application using OpenCV and Qt (PySide6) for camera calibration (mono/stereo).
Determines intrinsic, extrinsic, and lens distortion parameters using calibration patterns.

## Running the Application

```bash
make run                                               # uses the virtual environment .venv
uv run --with-requirements requirements.txt main.py    # without make
```

Language and size of the GUI are set by the user with `File > Settings`. For development they can
be fixed in `main.py`:
- `language`: `'en'` or `'de'`, `None` for the saved one
- `scaling`: size of the GUI, e.g. `1.5`, `None` for the saved one

## Tools

- `uv` for Python versions, virtual environments and packages, do not use `pip` directly.
  `make create_venv` creates or repairs `.venv`.
- `ruff` for linting and the order of imports
- `ty` for type checking

`uvx` runs `ruff` and `ty` without installing them.

## Dependencies

Listed with their minimum versions in `requirements.txt`: `opencv_python`, `numpy`,
`matplotlib`, `Pillow` and `PySide6_Essentials` (only QtCore, QtGui and QtWidgets are used).

PySide6 6.3 to 6.12 are tested, avoid newer functions. Importing `cv2` on Linux sets the paths
of its own Qt plugins, `remove_opencv_qt_paths()` in `miscTools/qt_plugins.py` removes them.

OpenCV 4.5.4 to 5 are supported. Results can have different shapes, e.g. OpenCV 5
returns features as `(n, 2)`, see `to_opencv4_shape()` in `load_functions.py`.

## Build/Lint/Test Commands

### Testing

The tests use pytest. The GUI tests use the Qt platform `offscreen` and need no display,
set e.g. `QT_QPA_PLATFORM=xcb` to see the windows. Use `QTest` for input by the user.

- A change is ready to commit when `make test` passes, it only uses the default environment `.venv`.
  Do not run other environments for it.
- Run the full set with `make test_all_py_versions` only before a new version is pushed to GitHub,
  that is after changing `toolboxClass/version.py`, or when the user asks for it.
- `make test_versions` is a faster check of the oldest and newest versions, only when asked for:
  Python 3.10 and 3.15, Ubuntu 22.04 and Debian 12.

```bash
make test                           # default, all tests with .venv, several at the same time
make test ARGS="-k stereo"          # some tests, ARGS is passed to pytest
make test_py3.12                    # one Python version
make test_distro_debian-13          # library versions of one Linux distribution
make test_all_distros               # all versions in tests/distros/
make test_versions                  # the four most important versions in parallel
make test_all_py_versions           # all Python versions and distributions, before a release

# without make
uv run --with-requirements requirements.txt --with pytest python -m pytest tests
```

| File | Content |
| --- | --- |
| `tests/test_calibration.py` | calibration with calculated feature positions, no images |
| `tests/test_examples.py` | detection and calibration of the example images, compared with the true parameters |
| `tests/test_target.py` | detection of the type and size of the target |
| `tests/test_partial.py` | detection of partially visible targets |
| `tests/test_scene.py` | positions of the cameras and targets for the 3D view |
| `tests/test_report.py` | calculations, pages and content of the calibration report |
| `tests/test_docs.py` | menus and images mentioned in the user manual |
| `tests/test_gui.py` | the complete application, only the file dialogs are replaced |
| `tests/test_translations.py` | complete and compiled translations |
| `tests/conftest.py` | fixtures `examples`, `app` and `make_app`, class `App` controls the GUI |
| `tests/generate_examples.py` | renders the example images with known camera parameters |

Example images:
- `DATASETS` in `tests/generate_examples.py` defines pattern, cameras and, for stereo,
  the pose of the second camera. New datasets are used by the parametrized tests automatically.
- The images are written to `examples/<quality>/<dataset>/cam<1|2>/`, with the qualities
  `perfect` and `imperfect`. The folder `examples/` is ignored by git.
- `pytest` only creates missing images. After changing the generator run it with `--update`
  (`make test` does this automatically), it keeps images which are up to date.
- The output has to be deterministic. Do not change the images of existing datasets
  unintentionally.

Add a test for each bug fix and new feature.

### Linting and Type Checking

```bash
# Style, syntax errors for Python 3.10, unused and unsorted imports
uvx ruff check

# Format the code
uvx ruff format

# Types, needs .venv to find the installed packages
uvx ty check
```

- The rules are defined in `ruff.toml` and `ty.toml`.
- Both tools have no findings, keep it that way. Prefer fixing the code to ignoring a rule.
- `missing-attribute` is ignored, as the mixins use attributes defined in other classes.
- Do not align code by hand, it is formatted automatically.

## Code Structure

```
main.py             # Start of the application, language and scaling
Makefile            # Run and test the toolbox
toolbox.spec        # Files included in the executable, see make exe
.github/workflows/  # Creates the executables and publishes them for tags like v2.0
ruff.toml, ty.toml  # Rules for linting and type checking
docs/               # User manual, create_docs.py creates its images and the PDF
tests/              # Tests, see above
  distros/          # Library versions of Linux distributions
toolboxClass/
  version.py        # Version of the toolbox, also mentioned in docs/UserManual.md
  _GUI.py           # Main GUI initialization and layout
  _Actions.py       # Mixin for menus, toolbar and status bar
  _Load.py          # Mixin for loading images and files
  _Calibration.py   # Mixin for calibration logic
  _Plot.py          # Mixin for visualization
  _Export.py        # Mixin for exporting results
  _Report.py        # Mixin for the calibration report
  _Delete.py        # Mixin for deleting images
  _Popups.py        # Mixin for popup dialogs
  _Session.py       # Mixin for the folders and checks of the dialog for a new session
  _Scene.py         # Mixin for the 3D view
  _Update.py        # Mixin for updating GUI
  _Language.py      # Mixin for i18n with gettext
  calibration_functions.py  # Core calibration algorithms
  fixed_functions.py        # Intrinsic parameters with fixed values
  load_functions.py         # File loading utilities
  target_functions.py       # Detection of the type and size of the target
  partial_functions.py      # Detection of partially visible radon targets
  pattern_functions.py      # Pattern generation
  scene_functions.py        # Positions of cameras and targets in space
  plot_functions.py         # Plotting utilities
  report_functions.py       # Calculations for the calibration report
  export_functions.py       # Export utilities
  delete_functions.py       # Delete utilities
  miscTools/
    misc_tools.py           # Utility functions
    quaternions.py          # Quaternion averaging
    datastring.py           # String data utilities
    plot_patterns.py        # Pattern visualization
    time_tools.py           # Timing utilities
    variables.py            # Values which inform widgets about changes
    widgets.py              # Widgets of the main window and the popups
    scene_plot.py           # Drawing of the 3D view, also used by the report
    scene_view.py           # Widget of the 3D view
    report_page.py          # Pages with texts, tables and charts for the report
    settings.py             # Settings saved for the next start
    theme.py                # Light and dark theme
    qt_plugins.py           # Use OpenCV and Qt in the same program
    scaling.py              # Scaling of the GUI for high resolutions
  locales/                  # Translations and compile_translations.py
```

## Architecture Pattern

**Mixin-based design**: All functionality is implemented as Mixin classes that are combined via multiple inheritance in `MRTCalibrationToolbox`.

```python
class MRTCalibrationToolbox(_GUI.Mixin, _Actions.Mixin, _Load.Mixin, _Popups.Mixin,
                            _Update.Mixin, _Calibration.Mixin, _Plot.Mixin,
                            _Export.Mixin, _Report.Mixin, _Delete.Mixin, _Language.Mixin):
```

Each Mixin class provides methods that become available on the main class. The main class is
no widget, the `QMainWindow` is `self.master` and the open `QDialog` is `self.popup`.

## Code Style Guidelines

### Imports
- Standard library first, then third-party, then local imports
- Group related imports together
- Use explicit imports over `from module import *`
- Place logging configuration after imports

```python
import logging
import cv2
import numpy as np
from toolboxClass.miscTools.time_tools import chronometer
```

### Formatting
- Formatted with `ruff format`, see `ruff.toml`
- At most 100 characters per line, double quotes
- Use 4 spaces for indentation
- Blank lines between logical blocks
- No trailing whitespace

### Types
- **No type hints used** in existing code
- NumPy arrays use explicit dtype: `np.float32`, `np.uint8`
- Variable types inferred from context

### Naming Conventions
- Classes: `PascalCase` (e.g., `MRTCalibrationToolbox`, `Mixin`)
- Functions/methods: `snake_case` (e.g., `run_single_calibration`)
- Variables: `snake_case` (e.g., `imgpoints`, `objpoints`)
- Constants: `UPPER_CASE` (e.g., `DEFAULT_WIDTH`)
- Actions of the menus: `self.act_name`
- GUI widgets: `self.btn_name`, `self.label_name`, `self.progbar`
- Values linked to widgets: `self.var_name = Variable()`, `IntVariable()` or `FloatVariable()`

### Error Handling
- Use try/except for user input validation
- Log errors with `logging.error()` or `logging.debug()`
- Show errors in GUI via labels
- Return `None` or `(False, None)` on failure
- Set logging level: `logging.basicConfig(level=logging.ERROR)`

```python
try:
    c_r = self.c_r.get()
    if c_r < 3:
        self.label_msg[1].setText(self._("R parameter must be greater than two"))
        b_continue = False
except ValueError:
    self.label_msg[1].setText(self._("R parameter can not be empty"))
    b_continue = False
```

### Documentation
- Use docstrings for functions with complex parameters
- Document Args and Returns for public functions

```python
def run_single_calibration(
    objpoints, imgpoints, size, n_cameras, m_stereo, flags_parameters, sample_indices
):
    """Run a single calibration (mono or stereo) on a sample of images.

    Args:
        objpoints: Object points for all images.
        imgpoints: Image points per camera [cam0_points, cam1_points].
        size: Image sizes per camera [(h, w), (h, w)].

    Returns:
        tuple: (rms, camera_matrices, dist_coefs, R, T) or None on failure.
    """
```

### Internationalization
- All user-facing strings use `self._()` for translation
- Translation files in `toolboxClass/locales/`
- Support for English (`en`) and German (`de`)
- Edit `<language>/LC_MESSAGES/base.po`, then compile, otherwise the changes have no effect:
  `uv run toolboxClass/locales/compile_translations.py`

```python
QLabel(self._("Settings calibration"))
```

### GUI Patterns
- Create functions of the menus and the toolbar with `create_action()` in `_Actions.py`, each one
  needs a hint. `update_actions()` enables them depending on the session, do not do it elsewhere
- Do not use fixed colors for texts and lines, see `miscTools/theme.py`. `update_theme()` is called
  after the theme was changed. Icons are black and drawn with the color of the text
- Show results with `ParameterTable`, its numbers are linked to variables
- Create popups with `layout = self.create_popup(title)` and show them with `self.show_popup()`
- Close popups with `self.popup.close()`, their widgets exist until the next popup is created
- Create buttons with `push_button()`, otherwise the enter key clicks the first one of a popup
- Connect signals to `variable.changed` to react to a new value
- Use `self.add_hint(widget, self._("..."))` for hints
- Disable buttons during long operations: `btn.setEnabled(False)`
- Call `self.update_popup()` during long operations, it returns `False` when the popup was closed

### OpenCV Usage
- Use `cv2.CALIB_*` flags for calibration
- Store camera matrices as `np.eye(3, dtype=np.float32)`
- Store distortion coefficients as `np.zeros((5, 1), dtype=np.float32)`
- Use `cv2.cornerSubPix()` for sub-pixel corner refinement

## Common Patterns

### Progress Updates
```python
self.set_progress(0.5)  # 50 %
if not self.update_popup():
    return  # closed by the user
```

### File Dialog
```python
file_names, _ = QFileDialog.getOpenFileNames(
    self.popup, title, "", self._("Text files") + " (*.txt)"
)
```

### Validation
```python
from toolboxClass.miscTools.widgets import FLOAT, INTEGER, VariableEntry

# only accepts digits, variable.get() raises a ValueError when the entry is empty
VariableEntry(variable, INTEGER)
```

## Key Algorithms

- **Clustering calibration**: Run multiple calibrations on random groups, average results
- **Stereo calibration**: Uses `cv2.stereoCalibrate()` with resolution adjustment
- **Mono calibration**: Uses `cv2.calibrateCamera()`
- **Euler angles**: `rotation_to_euler()` in `miscTools/misc_tools.py`, R = Rz Ry Rx
- **Quaternion averaging**: See `miscTools/quaternions.py`

## Partially visible targets

- The features of an image always have the shape `(n, 1, 2)` with all corners of the target, hidden
  ones are NaN. Use `visible_points()` before calling OpenCV with them and `np.nanmean()` for errors
- OpenCV only finds the first corners, `extend_grid()` adds the other visible ones
- `self.target_dots` are the squares `(column, row)` with a dot, they define the visible part

## New session

- `is_session_valid()` in `_Session.py` checks all settings, it enables `Start`. Add new conditions there
- `detection_images()` returns some images of the folders, do not read all of them for a detection
- `add_session()` imports the selected folders with `import_files()`, like files added later

## Fixed intrinsic parameters

- `GROUPS` in `fixed_functions.py` are the parameters which OpenCV can only fix together
- The names are `p1`, `p2` and `k3`, the names of the exported files are `k3`, `k4` and `k5`
- `self.fixed_names` are the parameters of the shown results which were not optimized, set it
  together with new results

## Calibration report

- `create_report()` in `_Report.py` returns a `Document`, each `report_...()` method adds one section
- All lengths of a `Document` are in points. Call `reserve()` before adding something of a new type
- It is independent of the theme and only uses matplotlib, do not use colors of `miscTools/theme.py`
- `self.calibration_info` are the settings of the shown results, the user can change the current ones.
  Call `remember_calibration()` together with new results

## Executable

- Find files with paths relative to `__file__`, this also works in the executable
- Add new files used by the program, e.g. a language, to `toolbox.spec`
- `main.py --check` starts the program, tests the included files and closes it again

## Contributing

- Maintain backward compatibility with Python 3.10+ (oldest tested version)
- Only use Qt modules included in `PySide6_Essentials`
- Document new features in `README.md` and `docs/UserManual.md`, then run `make docs`. It creates
  the screenshots, the animation and the PDF with `docs/create_docs.py`, do not edit them by hand
- Ensure i18n strings are added to translation files and compiled
- Run `ruff format`, `ruff check`, `ty check` and `make test` before committing a change
