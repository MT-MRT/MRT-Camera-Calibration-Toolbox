# MRT Camera Calibration Toolbox

## Introduction

The MRT Camera Calibration Toolbox is an application, developed in Python using OpenCV and Qt (PySide6), which determines the parameters of a camera's perspective projection by performing an intrinsic and extrinsic geometric calibration.

The application provides intrinsics, extrinsics and lens distortion parameters for each camera (two for stereo mode). For the stereo mode, the transformations between the individual camera coordinate systems are given as well. The information for each camera pose can be loaded using images or text files with the 2D points of the pattern. The calibration can be also made by using random groups from the total set of images. The computed parameters are then averaged over all groups, and both the final results and the results per calibration can be exported to text files. 

## Reasons for using this Toolbox

-   Calibration of multispectral stereo camera systems
-   Calibration of camera systems with different resolutions
-   Visualization of the reprojection error
-   Calibration with partially visible targets
-   Fixed intrinsic parameters, e.g. to calculate only the position of the cameras
-   Image Cover Visibility
-   Statistical validation by means of calibration with groups of images
-   Import and export of data
-   It's free!

## Requirements

To use the toolbox, the modules listed below have to be installed on your computer. 

The following versions are tested with `make test_all_py_versions`:

| Python | numpy | OpenCV (`opencv-python`) | matplotlib | Pillow | PySide6 |
| --- | --- | --- | --- | --- | --- |
| 3.10 | 2.2.6 | 5.1.0.95 | 3.10.9 | 12.3.0 | 6.12.1 |
| 3.11 | 2.4.6 | 5.1.0.95 | 3.11.2 | 13.0.0 | 6.12.1 |
| 3.12 | 2.5.5 | 5.1.0.95 | 3.11.2 | 13.0.0 | 6.12.1 |
| 3.13 | 2.5.5 | 5.1.0.95 | 3.11.2 | 13.0.0 | 6.12.1 |
| 3.14 | 2.5.5 | 5.1.0.95 | 3.11.2 | 13.0.0 | 6.12.1 |
| 3.15 | 2.5.5 | 5.1.0.95 | 3.11.2 | 13.0.0 | 6.12.1 |

The versions included in these Linux distributions are tested as well:

| Distribution | Python | numpy | OpenCV | matplotlib | Pillow | PySide6 |
| --- | --- | --- | --- | --- | --- | --- |
| Ubuntu 22.04 | 3.10 | 1.21.5 | 4.5.4 | 3.5.1 | 9.0.1 | 6.3.0 * |
| Ubuntu 24.04 | 3.12 | 1.26.4 | 4.6.0 | 3.6.3 | 10.2.0 | 6.6.0 * |
| Ubuntu 26.04 | 3.14 | 2.3.5 | 4.10.0 | 3.10.7 | 12.1.1 | 6.10.2 |
| Debian 12 (oldstable) | 3.11 | 1.24.2 | 4.6.0 | 3.6.3 | 9.4.0 | 6.4.2 * |
| Debian 13 (stable) | 3.13 | 2.2.4 | 4.10.0 | 3.10.1 | 11.1.0 | 6.8.2.1 |
| RHEL 10 with EPEL | 3.12 | 1.26.4 | 4.10.0 | 3.9.1 | 11.0.0 | 6.10.1 |

\* PySide6 is not included in these distributions, install it from PyPI, e.g. in a virtual environment. An old version is tested.

The minimum versions of numpy and OpenCV in `requirements.txt` are the versions available when Python 3.10 was released (October 2021). matplotlib 3.5 is the first version supporting PySide6. Only the package `PySide6_Essentials` is needed, it is also included in `PySide6`.

On Linux, Qt needs some libraries of the system to show windows with X11, e.g. `libxcb-cursor0` on Debian and Ubuntu.

## Installation

### Executable

Starting with version 2.0, the [releases](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/releases) contain executables for Windows and Linux (64 bit, x86). They include Python and all modules, nothing has to be installed. The start takes some seconds, as the file is unpacked each time.

- **Windows**: `MRT-Camera-Calibration-Toolbox-<version>-windows-x64.exe`. The file is not signed, so Windows can show a warning when it is started for the first time.
- **Linux**: `MRT-Camera-Calibration-Toolbox-<version>-linux-x64`. It needs glibc 2.35 or newer, e.g. Ubuntu 22.04 or Debian 12, but not RHEL 9. The OpenGL and font libraries of the system are used, they are included in all common desktops (`libegl1`, `libgl1` and `libfontconfig1` on Debian and Ubuntu). Allow to execute the file after the download:

```bash
chmod +x MRT-Camera-Calibration-Toolbox-*-linux-x64
./MRT-Camera-Calibration-Toolbox-*-linux-x64
```

### Source code

You can download the source code and execute the toolbox [main.py](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/main.py) directly on your computer through the Linux or Windows terminal:

```bash
cd path/to/your/toolbox
python3 main.py
```

With [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make` the requirements are installed automatically in the virtual environment `.venv`:

```bash
make run
```

The size of the program is adapted to the screen, e.g. twice as large on a 4K screen. To choose it yourself, use `File > Settings`, where the language can be changed as well. `File > Theme` selects a light or dark theme, by default the colors of the system are used. The images and charts also adapt to the size of the window.

## Getting Started

Check this animation of a running example of the MRT Camera Calibration Toolbox. 

![example](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/docs/example_single_chessboard.gif)

The dialog for a new session has four steps:

1. Select images or text files.
2. Select one camera or stereo.
3. Select the folder of each camera. This is optional, files can also be added to the session later.
4. Describe the target. The button `Detect from images` sets the pattern type, width and height. Up to 20 images of the selected folders are used, evenly distributed over all files, and the most frequent result is taken. Check the result, as the target has to be completely visible in most of the images. The feature distance can not be detected and has to be entered. A few asymmetric grids can be described by two sizes, e.g. 14x5 and 10x7, in this case the wider one is set.

`Start` imports all images of the selected folders.

All functions are in the menus, the toolbar only contains the most frequent ones. The status bar describes the active session and explains the entries of the menus.

| Menu | Content |
| --- | --- |
| File | start and close a session, add files, export the results, a report and the features, settings |
| Edit | move a feature, remove images |
| View | select the shown images, zoom, find an image, show the target, hide areas of the window |
| Calibration | run the calibration and set its options, they are also shown before each run |
| Help | user manual and versions |

The images of both cameras are shown side by side. The borders between the images, the charts and the results can be moved with the mouse.

### Results

The table on the right shows the mean and the standard deviation (SD) of the parameters. The standard deviation is only available when several groups of images are used.

For two cameras, the rotation matrix `R` and the translation vector `T` transform a point from the coordinate system of camera 1 to camera 2: `X2 = R X1 + T`. The camera distance `|T|` is the length of this vector, the shortest distance between the optical centers of both cameras. The Euler angles are another description of the same rotation, in degrees. The rotations are done around the fixed axes, first `x`, then `y`, then `z`: `R = Rz(z) Ry(y) Rx(x)`. They are only shown as a reference, the exported files contain the rotation matrix.

### Calibration report

`File > Export > Calibration Report` (`Ctrl+R`) or the button `Report` in the toolbar saves a PDF file with all results: a summary, the parameters with their standard deviation, charts of the reprojection errors, the image coverage and the lens distortion, the 3D view, a table with the error of each image and the images with the smallest and largest error. Images with an error of more than twice the median are marked. A notice is shown when images or features were changed after the calibration.

### 3D view

The tab `3D View` shows the cameras, their fields of view and all targets in space, to check the results of a calibration. Rotate it with the left mouse button, zoom with the mouse wheel and click on a target to select its image. `Top`, `Side` and `Camera` show it without perspective, to compare lengths.

- The filled targets are calculated with camera 1, the orange outlines with camera 2 and the rotation and translation between the cameras. Both are at the same place when the calibration is correct. The remaining difference is shown below in mm.
- The dotted rectangles show the field of view of camera 1 at some distances, e.g. 0.5 m, 1 m, 2 m, 3 m and 5 m. The dashed rectangles show how large the target would be at this distance, if it fits completely into the image. `Distance` selects the last marker.
- The distances are measured along the optical axis of camera 1. The lens distortion is ignored for the fields of view.

### Target

The target of the active session can be checked at any time with `View > Show Target`. It shows the pattern type, the size and a drawing of the target.

### Fixed intrinsic parameters

Known intrinsic parameters of a camera can be fixed in the calibration dialog or with `Calibration > Options`. They keep the entered value, all other parameters are calculated.

- Select the parameters and enter their values separately for each camera. `Load file` fills and selects all of them with the intrinsics exported from another calibration, afterwards they can be changed.
- The focal lengths `fx` and `fy`, the principal point `cx` and `cy` and the tangential distortion `p1` and `p2` can only be fixed together.
- When all parameters of both cameras are fixed, only the rotation and translation between the cameras are calculated.
- When different parameters are fixed for both cameras, each camera is calibrated on its own first, and then the rotation and translation with these results. Otherwise all parameters are optimized together.
- Fixed values have another color in the results and `fixed` instead of the standard deviation. This includes parameters fixed by the options, e.g. `k3`, and parameters loaded with `Load from file`.

### Partially visible targets

Images can also be used when they only show a part of the target, e.g. to get features close to the border of the image. This needs a radon target, a chessboard with three dots. Select the pattern type `Radon Chessboard` and `Partially visible target?` in the dialog for a new session.

- The three dots have to be visible in every image, as they define which part of the target is seen. Images without them or with less than 12 visible corners are rejected.
- The position of the dots on the target has to be known before the session can be started. `Detect dots` searches up to 20 images of the selected folders for one which shows the complete target, `Detect from images` finds them as well. Without such an image click on the three squares in the drawing of the target. Rotating the target by 180 degrees makes no difference.
- The width and height are always those of the complete target.
- For two cameras, the calibration uses the corners which are visible in both images of a pair. Pairs with less than 12 common corners are rejected.
- Hidden corners are `nan` in the exported features.

## Documentation

The [user manual](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/docs/UserManual.pdf) describes the use of the toolbox, the underlying calculations and the file formats. It can also be opened with `Help > User Manual`.

The text of the manual is in `docs/UserManual.md`. After changing it or the interface run `make docs`. This creates the screenshots, the animation and the PDF, needs `uv` and the libraries of [WeasyPrint](https://doc.courtbouillon.org/weasyprint/stable/first_steps.html), e.g. Pango.

## Tests

The tests check the calibration, the import and export and the complete GUI. Run all commands in the folder of the toolbox.

### With make

This needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`. The virtual environment and the example images are created when missing.

| Command | |
| --- | --- |
| `make test` | run all tests |
| `make test ARGS="-k stereo"` | run some tests, `ARGS` is passed to `pytest` |
| `make test_versions` | run all tests in parallel with the most important versions: Python 3.10 and 3.15, Ubuntu 22.04 and Debian 12 |
| `make test_all_py_versions` | run all tests with Python 3.10 to 3.15 and with the versions of the Linux distributions |
| `make test_all_distros` | run all tests only with the versions of the Linux distributions |
| `make test_distro_debian-13` | run all tests with the versions of one distribution |
| `make test_py3.12` | run all tests with one Python version |
| `make exe` | create a single executable file for the current system in the folder `dist` |
| `make docs` | create the images and the PDF of the user manual |
| `make create_examples` | create all example images again |
| `make create_venv` | create or repair the virtual environment `.venv` |

`make test_all_py_versions` downloads missing Python versions and creates the environments in the folder `.venvs`. The results are saved as `.venvs/<version>/test.log` or `.venvs/<distribution>/test.log`. By default several versions are tested at the same time, use e.g. `JOBS=1` to change it.

`make test` is the usual check of a change, `make test_all_py_versions` the one before publishing a new version. `make test_versions` is a faster check of the oldest and newest versions. It runs the four versions and several tests of each at the same time, use e.g. `MAIN_WORKERS=2` to change the number of tests or `MAIN_VERSIONS="test_py3.10 test_distro_debian-12"` to select other versions.

`make test` runs several tests at the same time. Use e.g. `WORKERS=4` to change the number or `WORKERS=0` to run them one after another.

The versions of each distribution are defined in `tests/distros/<distribution>.txt`. They are installed from PyPI with a Python from uv, so the packages of the distribution itself are not tested. The patch version of Python can differ, as not all of them are available in uv. For Ubuntu 24.04 matplotlib is compiled, which needs a C++ compiler. RHEL 8 and 9 are not tested, as their Python versions 3.6 and 3.9 are older than 3.10.

An existing `.venv` keeps its Python version and its packages. Use another folder with e.g. `make test VENV=.venv2`.

The following sections describe how to use the tests without `make`.

### Setup

Install the requirements and `pytest`, e.g. in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt pytest
```

### Running the tests

```bash
python3 -m pytest tests
```

This takes a few minutes, `make test` is faster. No display is needed, as the GUI tests use the platform `offscreen` of Qt and do not open visible windows. To see the windows, select the platform of your desktop, e.g. on Linux:

```bash
QT_QPA_PLATFORM=xcb python3 -m pytest tests/test_gui.py
```

To run only some of the tests:

```bash
python3 -m pytest tests/test_calibration.py   # one file
python3 -m pytest tests -k stereo             # all tests with "stereo" in their name
python3 -m pytest tests -x                    # stop at the first failure
```

| File | Content |
| --- | --- |
| `tests/test_calibration.py` | calibration with calculated feature positions and order of the files, no images needed |
| `tests/test_examples.py` | detection and calibration with the example images, compared with the true camera parameters |
| `tests/test_target.py` | detection of the type and size of the target |
| `tests/test_partial.py` | detection of partially visible targets |
| `tests/test_scene.py` | positions of the cameras and targets in the 3D view |
| `tests/test_report.py` | calculations, pages and content of the calibration report |
| `tests/test_docs.py` | menus and images mentioned in the user manual |
| `tests/test_gui.py` | the complete application, only the file dialogs are replaced |
| `tests/test_translations.py` | complete and compiled translations |
| `tests/conftest.py` | helpers to control the GUI in the tests |
| `tests/generate_examples.py` | creates the example images |

### Example images

The tests use synthetic images of different targets and resolutions with known camera parameters. Missing images are created automatically in the folder `examples`, which is not part of the repository. They can also be created manually, e.g. to try the toolbox:

```bash
python3 tests/generate_examples.py                       # both qualities
python3 tests/generate_examples.py --quality perfect     # ideal images
python3 tests/generate_examples.py --quality imperfect   # slight distortion, blur, noise and uneven illumination
python3 tests/generate_examples.py --update              # only missing or outdated images
```

The images are saved as `examples/<quality>/<dataset>/cam<1|2>/img_XX.png`. The pattern type, size and feature distance to enter in the toolbox are listed in `DATASETS` in `tests/generate_examples.py`.

The `radon` datasets show a chessboard with round outer squares and three markers near the center, use the pattern type `Radon Chessboard` for them. In `stereo_radon_converging` the optical axes of the cameras are not parallel, but intersect at an angle of about 30 degrees. In the `partial` datasets the target is cut off by the border of the image, except in `img_02.png`.

Existing images are not updated by `pytest`. After changing `tests/generate_examples.py` run it again with `--update`, `make test` does this automatically. Changes of the formatting or comments do not create the images again.

## Translations

The texts are translated in `toolboxClass/locales/<language>/LC_MESSAGES/base.po`. After changing these files compile them, otherwise the changes have no effect:

```bash
python3 toolboxClass/locales/compile_translations.py
```

`tests/test_translations.py` checks that all texts are translated and compiled.

## Versions

**Version 1.2 is the last version with tkinter.** Since version 2.0 the interface uses Qt (PySide6). Use [version 1.2](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/releases/tag/v1.2) if Qt can not be installed on your system.

| Version | Date | Interface | Changes |
| --- | --- | --- | --- |
| [2.0.1](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/releases/tag/v2.0.1) | December 2026 | Qt | Fixes the Linux executable on newer distributions: it uses the font libraries of the system, and other programs, e.g. to open a PDF, are no longer started with the libraries of the executable. |
| [2.0](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/releases/tag/v2.0) | December 2026 | Qt | New interface with menus, settings and a light and dark theme. Adds the calibration report, the 3D view, partially visible targets, fixed intrinsic parameters and the first executables for Windows and Linux. |
| [1.2](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/releases/tag/v1.2) | December 2026 | tkinter | Last version with tkinter. Detects the type and size of the target, supports OpenCV 5, radon targets (called `Chessboard SB`) and high-resolution screens. Fixes many errors, including some which changed the results: too high reprojection errors of flat targets, mixed up image pairs in stereo mode and wrong exported principal points for different resolutions. |
| [1.1.1](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/releases/tag/v1.1.1) | May 2024 | tkinter | Released to get a DOI from Zenodo, contains all changes since 1.1: move detected features, locate images by a click in the chart, a list of rejected images after an import, a better detection of symmetric grids and averaging only the 75 % of the calibrations with the smallest errors. |
| [1.1](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/releases/tag/v1.1) | October 2019 | tkinter | Adds the languages English and German and hints for the elements of the interface. Fixes some errors, e.g. the window size with two screens. |
| [1.0](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/releases/tag/v1.0) | September 2019 | tkinter | First complete version. |

## Publishing a version

1. Describe the version in the section [Versions](#versions). Set it in `toolboxClass/version.py` and `docs/UserManual.md`, run `make docs` and `make test_all_py_versions`.
2. Push the commit and a tag with the same version, e.g. `git tag v2.0` and `git push origin v2.0`.

The GitHub action `.github/workflows/executables.yml` then creates the executables for Windows and Linux, tests their start and publishes them in the release of this tag. A missing release is created, the text of an existing one is kept. The action can also be started by hand on GitHub, then the executables are only saved as artifacts of the run.

## Contributing 

Contributions are very welcome. Open a fresh issue to start a discussion around a feature idea or a bug.

## Acknowledgments

For [quaternions.py](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/toolboxClass/miscTools/quaternions.py) code based on: Christoph Hagen. "averaging quaternions". Available here: [https://github.com/christophhagen/averaging-quaternions](https://github.com/christophhagen/averaging-quaternions)

Toolbar icons obtain from: [https://www.iconfinder.com](https://www.iconfinder.com)

## Citation

Please cite the following paper when using our toolbox it in your research project:
```BibTeX
@INPROCEEDINGS{Schramm2021,
  author  = {Schramm, Sebastian and Rangel, Johannes and Aguirre Salazar, Daniela and Schmoll, Robert and Kroll, Andreas},
  title   = {Multispectral Geometric Calibration of Cameras in Visual and Infrared Spectral Range},
  journal = {IEEE Sensors},
  year    = {2021},
  volume  = {21},
  number  = {2},
  pages   = {2159-2168},
  doi     = {10.1109/JSEN.2020.3019959},
  url     = {https://ieeexplore.ieee.org/document/9178752},
}
```

## Contact

If you have any questions, please email Daniela Aguirre Salazar at daguirres@unal.edu.co or Robert Schmoll at robert.schmoll@mrt.uni-kassel.de.

[Visit us](https://www.uni-kassel.de/maschinenbau/institute/analyse-und-regelung-technischer-systeme/mess-und-regelungstechnik/startseite)

<p align="center">
  <a href="https://www.uni-kassel.de/maschinenbau/institute/analyse-und-regelung-technischer-systeme/mess-und-regelungstechnik/startseite"><img src="https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/docs/MRT-Logo.png" alt="MRT" width="250"/>
</p>
