# MRT Camera Calibration Toolbox

**Technical Report and User Manual**

Daniela Aguirre-Salazar, B. Sc.

Supervisors: Sebastian Schramm, M. Sc. (sebastian.schramm@mrt.uni-kassel.de) and Johannes Rangel, M. Sc. (johannes.rangel@mrt.uni-kassel.de)

University of Kassel, Mechanical Engineering, Institute for System Analytics and Control, Department of Measurement and Control, Univ.-Prof. Dr.-Ing. Andreas Kroll

*Version 1.0 was published in 2019. This manual describes version 2.0 with the Qt interface.*

## 1 General Information

The MRT Camera Calibration Toolbox is an application, developed in Python using OpenCV and Qt (PySide6), which determines the parameters of a camera's perspective projection by performing an intrinsic and extrinsic geometric calibration. It provides intrinsics, extrinsics and lens distortion parameters for each camera (two for the stereo mode). For the stereo mode, the transformation between the coordinate systems of the cameras is given as well.

The information for each camera pose can be loaded using images or text files with the 2D points of the pattern. The calibration can also be made by using random subgroups from the total set of images. The computed parameters are then averaged over all subgroups, and both the final results and the results per calibration can be exported to text files.

![Main window after a calibration in stereo mode](images/overview.png)

Section 2 explains the background of the calibration, section 3 the installation. Section 4 describes a complete calibration step by step, and section 5 further functions. The formats of all files are listed in section 6.

## 2 Geometrical Camera Calibration

### 2.1 Motivation

The parameters of the perspective projection are required for the reconstruction of spatial data from cameras, for example when creating 3D thermograms from depth sensors and thermal imaging cameras. The toolbox was developed for calculating these parameters via an intuitive graphical user interface with feedback during the calibration process, visualization of the calculated parameters, handling of different sized images for the stereo mode and handling of typical user errors.

By means of the RMS and the distance error, it can easily be determined which images are not suitable for the calibration. By using groups of images, the parameters of the camera can be analyzed statistically.

### 2.2 Calibration targets

A calibration target with known dimensions is required, so that every image provides several correspondences between 3D and 2D points.

![Chessboard 9x6, chessboard with dots (radon target) 14x9, asymmetric grid 9x4 and symmetric grid 7x6](images/targets.png)

| Pattern type | Features | Width and height |
| --- | --- | --- |
| Chessboard | inner corners of the squares | number of inner corners |
| Radon Chessboard | the same, for radon targets with a round border and three dots near the center. The detection is more robust against noise and also works for normal chessboards. It was called `Chessboard SB` before version 2.0 | number of inner corners |
| Asymmetric Grid | centers of the circles, every second row is shifted | number of rows and number of circles in each row |
| Symmetric Grid | centers of the circles, e.g. LEDs | number of circles |

The feature distance is the distance between two neighboring corners or circles in mm, for asymmetric grids the distance between two circles in the same row. For chessboards, one of width and height should be even and the other one odd. Otherwise the target looks the same when it is rotated by 180 degrees.

### 2.3 Camera calibration

Using the detected 2D points of a target (image points $x$) and the corresponding 3D points (object points $op$) from several poses, the OpenCV function `calibrateCamera()` finds the camera matrix $c$ and the distortion coefficients $d$ (intrinsics) [1]. For stereo images, the function `stereoCalibrate()` calculates the spatial transformation between the coordinate systems of the two cameras as well.

### 2.4 Projection of the object points

For each camera $j$ and each pose, the position of the target is given by a rotation matrix $R_j$ and a translation vector $T_j$. They are estimated with the OpenCV function `solvePnP()`. The function `projectPoints()` then calculates the projected points $\hat{x}_j$.

In stereo mode, a second set of projected points $\hat{x}^s_j$ is calculated with the pose seen by the other camera and the transformation $R$, $T$ between the cameras. For the projection from the first to the second camera:

$$\hat{R}_2 = R \cdot R_1 \qquad \hat{T}_2 = R \cdot T_1 + T \qquad (1)$$

For the projection from the second to the first camera:

$$\hat{R}_1 = R^{-1} \cdot R_2 \qquad \hat{T}_1 = R^{-1} \cdot T_2 - R^{-1} \cdot T \qquad (2)$$

The error returned by OpenCV only uses the pose which fits best to both cameras. The error shown by the toolbox uses the projection from one camera to the other one, and therefore also shows errors of the extrinsic parameters.

### 2.5 Images with different sizes

The function `stereoCalibrate()` only has one parameter for the image size. For cameras with different resolutions, the smaller image ($w_{min}$, $h_{min}$) is centered in the larger one ($w_{max}$, $h_{max}$) by moving its image points:

$$\tilde{x} = x + (w_{adj}, h_{adj}) \qquad w_{adj} = \frac{w_{max} - w_{min}}{2} \qquad h_{adj} = \frac{h_{max} - h_{min}}{2} \qquad (3)$$

This changes neither the distortion coefficients nor the focal lengths. Only the principal point ($\tilde{c}_x$, $\tilde{c}_y$) has to be corrected afterwards:

$$c_x = \tilde{c}_x - w_{adj} \qquad c_y = \tilde{c}_y - h_{adj} \qquad (4)$$

### 2.6 Reprojection error

The pixel distance error of a feature $i$ is the distance between the detected point and its projection. In stereo mode, the projection from the other camera $\hat{x}^s$ is used:

$$e_i = \| x_i - \hat{x}_i \| \qquad (5)$$

The root mean square (RMS) error of one image with $n$ visible features is:

$$RMS_{image} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} e_i^2} \qquad (6)$$

The RMS error of a camera is calculated in the same way with all features of all its images, and the total error in stereo mode with all features of both cameras. For completely visible targets, this is the root mean square of the errors of all images.

### 2.7 Averaging the results of several groups

When several groups of images are calibrated, only the calibrations up to the 75th percentile of the RMS error are used. The intrinsic parameters and the translation vector are averaged, and the standard deviation of the intrinsic parameters is calculated. Rotation matrices can not be averaged directly. They are converted to quaternions, which are averaged with the algorithm described in [2]. The implementation is based on [3].

## 3 Installation

The toolbox is tested on Linux with Python 3.10 to 3.15. The required packages are OpenCV, numpy, matplotlib, Pillow and PySide6 (Qt), the tested versions are listed in the file `README.md`. The source code is available at <https://github.com/MT-MRT/MRT-Camera-Calibration-Toolbox>. Start it in its folder with:

```
python3 -m pip install -r requirements.txt
python3 main.py
```

With [uv](https://docs.astral.sh/uv/) and `make`, the command `make run` installs the packages in a virtual environment and starts the toolbox.

The toolbox is licensed under the GNU General Public License v3.0, see <https://www.gnu.org/licenses/gpl-3.0.html>.

## 4 Calibrating step by step

All functions are in the menus. The toolbar contains the most frequent ones, functions which are not available yet are gray. The status bar explains the entries of the menus and describes the active session. Keep the mouse over a part of the window to get an explanation.

![Toolbar](images/toolbar.png)

### 4.1 Start a new session

The dialog is shown after the start and with `File > New Session` (`Ctrl+N`).

![Dialog for a new session](images/session.png)

1. Select the file type. `Images` is the usual one, `Text` is for files with the points, see section 6.1.
2. Select `One camera` or `Stereo`.
3. Select the folder with the images, in stereo mode one for each camera. The number of files is shown. This step is optional, but the target can only be detected with a folder.
4. Describe the target. `Detect from images` sets the pattern type, width and height. It uses up to 20 images, evenly distributed over the folders. Check the result, as the target has to be completely visible in most of these images. The drawing shows the target. The feature distance in mm can not be detected and has to be entered.
5. Click on `Start`. All images of the selected folders are imported.

`Start` is only available when all settings are valid. Problems are explained below the settings. A warning is shown when width and height are not an odd and an even number.

In stereo mode both folders need the same number of images. They are sorted by name, including numbers in the name, and the first image of camera 1 belongs to the first image of camera 2.

For text files, the file with the 3D points of the target has to be selected and the size of the images has to be entered instead.

### 4.2 Add images

The images of the folders selected in the dialog are imported at the start. Add more of them at any time with `File > Add Folder` (`Ctrl+Shift+O`), in stereo mode one folder for each camera. For one camera, single images can be added with `File > Add Images` (`Ctrl+O`). JPG and PNG files are supported.

![Import of the images](images/import.png)

Images are rejected when the target is not found, e.g. because of a low contrast or a wrong size of the target. In stereo mode, both images of a pair are ignored in this case. Images which are already part of the session or have a different size are not imported either. `more details` lists the files.

### 4.3 Check the images

Select an image in the data browser on the left. The tabs show:

| Tab | Content |
| --- | --- |
| Original | the image |
| Features | the detected features, each row has another color |
| Cloud Map | the distribution of the features of all images. The target was never in the dark blue areas. For a good calibration the whole image should be covered |
| Intrinsic | the detected features in blue, and after a calibration their projection in red |
| Extrinsic | the same with the projection from the other camera, only in stereo mode |
| 3D View | the cameras and targets in space, see section 5.1 |

![Features, cloud map, intrinsic and extrinsic](images/tabs.png)

Zoom with the mouse wheel. `View > Reset Zoom` (`Ctrl+0`) shows the complete image again. After clicking on `Locate`, a click in the image selects the first image with a target at this position.

### 4.4 Calibrate

Open the dialog with `Calibration > Run` (`F5`).

![Dialog for the calibration](images/calibrate.png)

For a single calibration with all images, keep the values and click on `Calibrate`. To get the standard deviation of the parameters, enter the number of groups $k$ and the number of images in each group $r$. The images of each group are selected randomly. Usually, at least $r = 10$ images should be used. When there are not enough different groups, $k$ is reduced.

The options are described in the documentation of OpenCV [1]:

| Option | Effect |
| --- | --- |
| Use intrinsics guess | starts with a focal length of the size of the image and a centered principal point |
| Fix principal point | the principal point stays in the center of the image |
| Fix aspect ratio | the ratio of `fx` and `fy` is not changed |
| Set zero tangent distance | no tangential distortion, `p1 = p2 = 0` |
| Fix distortion coefficients | the selected coefficients are zero |

To use other fixed values, see section 5.2.

### 4.5 Check the results

The table on the right shows the mean and the standard deviation (SD) of the parameters. The standard deviation is only available for several groups. `fx`, `fy`, `cx` and `cy` are the focal lengths and the principal point in pixels. The distortion coefficients are shown in the order of OpenCV: `k1`, `k2`, `p1`, `p2` and `k3`.

In stereo mode, the rotation matrix $R$ and the translation vector $T$ transform a point from camera 1 to camera 2: $X_2 = R \cdot X_1 + T$. The camera distance $|T|$ is the shortest distance between the optical centers of both cameras. The Euler angles describe the same rotation in degrees. The rotations are done around the fixed axes, first $x$, then $y$, then $z$: $R = R_z \cdot R_y \cdot R_x$.

The upper charts show the RMS error of each image, the dashed line is the mean. The lower charts show the error of each feature of the selected image. Click on a bar to select this image or feature. The selected feature has a circle in the tabs `Intrinsic` and `Extrinsic`.

Images with a much larger error than the other ones are often blurred or have wrong features. Select them in the data browser and remove them with the `Del` key, the files are not deleted. The results are then marked as `Not Updated` until the next calibration.

### 4.6 Export the results

`File > Export > Mean Parameters` (`Ctrl+E`) saves the intrinsic parameters of each camera and the extrinsic parameters. `File > Export > Parameters of Every Subsample` saves the parameters of each group for a statistical analysis. The formats are described in section 6.

`File > Export > Calibration Report` (`Ctrl+R`) saves all results as a PDF file, see section 4.7.

`File > Close Session` (`Ctrl+W`) removes all images and results from the toolbox, e.g. to calibrate another camera.

### 4.7 Calibration report

`File > Export > Calibration Report` (`Ctrl+R`) or the button `Export` in the toolbar creates a PDF file to document and check a calibration. It uses the language of the program.

![First pages of a calibration report](images/report.png)

| Section | Content |
| --- | --- |
| Summary | date, target, method and options of the calibration, errors, field of view and noticeable images |
| Intrinsic and extrinsic parameters | mean and standard deviation (SD), fixed values are marked |
| Reprojection errors | RMS error of each image, distribution of the errors and mean error in each region of the image |
| Image coverage and lens distortion | positions of all features and displacement of the image points by the distortion |
| Positions of the cameras and targets | 3D view from two directions |
| Results of the groups | variation of the parameters, only for several groups |
| Images | error, number of features, distance and tilt of the target for each image |
| Images with the smallest and largest error | detected features and calculated positions |
| Values for OpenCV | all parameters with more decimals and the versions of the software |

- A notice is shown on the first page when images or features were changed after the calibration. Images added afterwards are not included.
- Images with an error of more than twice the median are listed on the first page and red in the charts and the table.
- The tilt is the angle between the target and the image plane. Different tilts are needed to determine the focal length reliably.
- The report contains the file names of the images, but not their folders.

## 5 Further functions

### 5.1 3D view

The tab `3D View` shows the cameras, their fields of view and all targets in space, to validate a calibration. Rotate it with the left mouse button, zoom with the mouse wheel and click on a target to select its image. `Top`, `Side` and `Camera` show it without perspective, to compare lengths.

![3D view of two cameras](images/view3d.png)

- The filled blue targets are calculated with camera 1, the orange outlines with camera 2 and the transformation between the cameras. Both are at the same place when the calibration is correct. The remaining difference is shown below in mm.
- The dotted rectangles are the field of view of camera 1 at some distances, e.g. 0.5 m, 1 m, 2 m, 3 m and 5 m. The dashed rectangles show how large the target would be at this distance, if it fits completely into the image. `Distance` selects the last one.
- The distances are measured along the optical axis of camera 1. The lens distortion is ignored for the fields of view.

### 5.2 Fixed intrinsic parameters

Known intrinsic parameters can be fixed in the calibration dialog or with `Calibration > Options`. They keep the entered value, all other parameters are calculated. The settings are separate for each camera.

`Load file` fills and selects all parameters with the intrinsics exported from another calibration. Afterwards they can be changed. When all parameters of both cameras are fixed, only the transformation between the cameras is calculated. This is useful when each camera was calibrated before with more suitable images.

![Dialog and results with fixed parameters](images/fixed.png)

- The focal lengths `fx` and `fy`, the principal point `cx` and `cy` and the tangential distortion `p1` and `p2` can only be fixed together.
- When different parameters are fixed for both cameras, each camera is calibrated on its own first, and then the transformation between them. Otherwise all parameters are optimized together.
- Fixed values are green in the results and have `fixed` instead of the standard deviation. This includes parameters fixed by the options and loaded parameters.

### 5.3 Partially visible targets

To get features close to the border of the image, the target often has to be cut off. This is possible with a radon target, a chessboard with three dots near its center. Select the pattern type `Radon Chessboard` and `Partially visible target?` in the dialog for a new session. The width and height are always those of the complete target.

![Selected dots and detected features of a partially visible target](images/partial.png)

- The three dots have to be visible in every image, as they define which part of the target is seen. At least 12 corners are needed.
- The position of the dots on the target has to be known before the session can be started. `Detect dots` searches up to 20 images of the selected folders for one which shows the complete target. Without such an image, click on the three squares in the drawing. Rotating the target by 180 degrees makes no difference.
- In stereo mode, the calibration uses the corners which are visible in both images of a pair. Pairs with less than 12 common corners are rejected.

### 5.4 Use existing parameters

To check existing parameters with new images, select `Load from file` in the calibration dialog. Then select the files with the intrinsic parameters, and in stereo mode also with the extrinsic parameters. The errors are calculated without changing the parameters. When no file with extrinsic parameters is selected, they are calculated with the loaded intrinsic parameters.

### 5.5 Correct a feature

1. Activate `Edit > Move Feature` and select the number of the feature above the images. It has a circle in the image.
2. Click on the correct position in the image.
3. Select `Edit > Apply New Position` and confirm it.

The calibration has to be repeated afterwards.

### 5.6 Settings

`File > Settings` changes the language (English or German) and the size of the program. By default, the size is adapted to the screen. The changes are used after the next start. `File > Theme` selects light or dark colors and is applied immediately.

`View` hides the data browser, the results or the charts, to get more space for the images. The borders between these areas can also be moved with the mouse. `View > Show Target` shows the target of the active session.

## 6 File formats

### 6.1 Points of the target and images

A session with text files needs the 3D points of the target and the 2D points of each image. `File > Export > Features` creates these files from a session with images.

The coordinates of the 3D points in mm are separated by commas. Example for the points (0, 0, 0) and (0, 50, 0):

```
0.0,0.0,0.0,0.0,50.0,0.0
```

Each image has its own file with the 2D points in pixels, in the same order as the 3D points. Hidden points are `nan`. Example for the points (198, 19) and (199, 37):

```
198.0,19.0,199.0,37.0
```

### 6.2 Intrinsic parameters

The numbers in a row are separated by tabs. The distortion coefficients are `k1`, `k2`, `p1`, `p2` and `k3`.

```
Camera Matrix
700.9505070375	0.0000000000	323.9205904991
0.0000000000	700.9658209894	232.6976797684
0.0000000000	0.0000000000	1.0000000000

Distortion Coefficients
-0.0088901726
0.0846556972
-0.0002237340
-0.0000868845
-0.0926132911
```

### 6.3 Extrinsic parameters

```
Rotation Matrix between Cameras
0.8736633077	-0.1350541876	-0.4674107308
0.0964065777	0.9897064691	-0.1057680330
0.4768838398	0.0473441806	0.8776903394

Translational Vector between Cameras
189.6808117860
42.5308911468
48.8255746486
```

### 6.4 Parameters of every group

The selected folder contains one file for each parameter. Every line is the result of one group, in the same order in all files.

| File | Content |
| --- | --- |
| `fx_cam_1.txt`, ... | one intrinsic parameter of a camera: `fx`, `fy`, `cx`, `cy` and `k1` to `k5`. The files `k3`, `k4` and `k5` contain `p1`, `p2` and `k3` |
| `rotation.txt` | the three rows of the rotation matrix, e.g. `[0.87 -0.13 -0.47],[0.10 0.99 -0.10],[0.48 0.04 0.88]` |
| `translation.txt` | the translation vector, e.g. `189.92,42.62,47.93` |
| `rms.txt` | the RMS error of the calibration |
| `samples.txt` | the images of each camera which were used, e.g. `[[a/1.png,a/5.png],[b/1.png,b/5.png]]` |

## 7 Licenses of the icons

| Icon | Link | License |
| --- | --- | --- |
| Delete | <https://www.iconfinder.com/icons/309090/close_cross_delete_icon> | Creative Commons (Attribution-Share Alike 3.0 Unported) |
| Export, Export All | <https://www.iconfinder.com/icons/216190/export_icon> | Creative Commons (Attribution-Share Alike 3.0 Unported) |
| Folder | <https://www.iconfinder.com/icons/211608/folder_icon> | MIT License |
| Open | <https://www.iconfinder.com/icons/227587/file_icon> | Creative Commons (Attribution-Share Alike 3.0 Unported) |
| Play | <https://www.iconfinder.com/icons/326581/circle_fill_play_icon> | Free for commercial use |
| Plus | <https://www.iconfinder.com/icons/183316/add_plus_icon> | Free for commercial use |
| Settings | <https://www.iconfinder.com/icons/185095/settings_streamline_icon> | Free for commercial use (Include link to authors website) |
| Zoom Less | <https://www.iconfinder.com/icons/106233/out_zoom_icon> | Free for commercial use |
| Zoom More | <https://www.iconfinder.com/icons/106237/in_zoom_icon> | Free for commercial use |

## References

[1] OpenCV dev team, "Camera Calibration and 3D Reconstruction", <https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html>

[2] F. L. Markley, Y. Cheng, J. L. Crassidis and Y. Oshman, "Averaging quaternions", Journal of Guidance, Control, and Dynamics, vol. 30, no. 4, pp. 1193-1197, 2007

[3] Christoph Hagen, "(Correctly) averaging quaternions", <https://github.com/christophhagen/averaging-quaternions>, 2019
