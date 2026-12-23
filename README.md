# MRT Camera Calibration Toolbox [![Codacy Badge](https://app.codacy.com/project/badge/Grade/f2d4f09669584c09ae3de9487eb7a14e)](https://www.codacy.com/gh/MT-MRT/MRT-Camera-Calibration-Toolbox/dashboard?utm_source=github.com&amp;utm_medium=referral&amp;utm_content=MT-MRT/MRT-Camera-Calibration-Toolbox&amp;utm_campaign=Badge_Grade)

## Introduction

The MRT Camera Calibration Toolbox is an application, developed in Python using OpenCV and tkinter, which determines the parameters of a camera's perspective projection by performing an intrinsic and extrinsic geometric calibration.

The application provides intrinsics, extrinsics and lens distortion parameters for each camera (two for stereo mode). For the stereo mode, the transformations between the individual camera coordinate systems are given as well. The information for each camera pose can be loaded using images or text files with the 2D points of the pattern. The calibration can be also made by using random subgroups from the total set of images. The computed parameters are the averaged over all iterations, and both the final results and the results per calibration can be exported to text files. 

## Reasons for using this Toolbox

-   Calibration of multispectral stereo camera systems
-   Calibration of camera systems with different resolutions
-   Visualization of the reprojection error
-   Image Cover Visibility
-   Statistical validation by means of calibration with subsets
-   Import and export of data
-   It's free!

## Requirements

To use the toolbox, the modules listed below have to be installed on your computer. 

-   Python3 (Tested for Python 3.10 to 3.15)
-   OpenCV 4.13 or 5.1
-   tkinter 8.6 or 9.0
-   PIL 6.1.0
-   numpy 1.22.0
-   matplotlib 3.1.1

## Installation

You can download the source code and execute the toolbox [main.py](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/main.py) directly on your computer through the Linux or Windows terminal:

```bash
cd path/to/your/toolbox
python3 main.py
```

With [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make` the requirements are installed automatically in the virtual environment `venv`:

```bash
make run
```

## Getting Started

Check this animation of a running example of the MRT Camera Calibration Toolbox. 

![example](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/docs/example_single_chessboard.gif)

## Documentation

Further information on the use of the Toolbox and the underlying calculations can be found in [this pdf](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/docs/UserManual.pdf).

## Tests

The tests check the calibration, the import and export and the complete GUI. Run all commands in the folder of the toolbox.

### With make

This needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`. The virtual environment and the example images are created when missing.

| Command | |
| --- | --- |
| `make test` | run all tests |
| `make test ARGS="-k stereo"` | run some tests, `ARGS` is passed to `pytest` |
| `make test_all_py_versions` | run all tests with Python 3.10 to 3.15 |
| `make test_py3.12` | run all tests with one Python version |
| `make create_examples` | create the example images again |
| `make create_venv` | create or repair the virtual environment `venv` |

`make test_all_py_versions` downloads missing Python versions and creates the environments in the folder `.venvs`. The results of each version are saved as `.venvs/<version>/test.log`. By default several versions are tested at the same time, use e.g. `JOBS=1` to change it.

An existing `venv` keeps its Python version and its packages. Use another folder with e.g. `make test VENV=venv2`.

The following sections describe how to use the tests without `make`.

### Setup

Install the requirements and `pytest`, e.g. in a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt pytest
```

### Running the tests

```bash
python3 -m pytest tests
```

This takes about half a minute. The GUI tests open and close many windows. On Linux they can be hidden with a virtual display (package `xvfb` or `xorg-server-xvfb`):

```bash
xvfb-run -a python3 -m pytest tests
```

Without any display the GUI tests are skipped, all other tests still run.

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
```

The images are saved as `examples/<quality>/<dataset>/cam<1|2>/img_XX.png`. The pattern type, size and feature distance to enter in the toolbox are listed in `DATASETS` in `tests/generate_examples.py`.

Existing images are not updated by the tests. After changing `tests/generate_examples.py` run it again.

## Translations

The texts are translated in `toolboxClass/locales/<language>/LC_MESSAGES/base.po`. After changing these files compile them, otherwise the changes have no effect:

```bash
python3 toolboxClass/locales/compile_translations.py
```

`tests/test_translations.py` checks that all texts are translated and compiled.

## Contributing 

Contributions are very welcome. Open a fresh issue to start a discussion around a feature idea or a bug.

## Acknowledgments

For [quaternions.py](https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox/blob/master/quaternions.py) code based on: Christoph Hagen. "averaging quaternions". Available here: [https://github.com/christophhagen/averaging-quaternions](https://github.com/christophhagen/averaging-quaternions)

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
