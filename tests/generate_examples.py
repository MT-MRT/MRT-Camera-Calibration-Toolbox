"""Render synthetic calibration images with known camera parameters.

Usage (from the project folder):

    python tests/generate_examples.py                       # both qualities
    python tests/generate_examples.py --quality perfect
    python tests/generate_examples.py --quality imperfect
    python tests/generate_examples.py --update              # only outdated images

perfect:   ideal pinhole camera, sharp and noise free.
imperfect: slight lens distortion, blur, noise and uneven illumination.

The images are written to examples/<quality>/<dataset>/cam<1|2>/img_XX.png.
The output is deterministic: the same code always creates the same images.
"""

import argparse
import ast
import hashlib
import os
import zlib
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
QUALITIES = ("perfect", "imperfect")
SUPERSAMPLING = 3

# size is (width, height) in pixels, cx and cy are relative to the center
Camera = namedtuple("Camera", "size fx fy dx dy")
# pose of the second camera relative to the first one: x2 = R * x1 + T
Stereo = namedtuple("Stereo", "R T")
# width, height and distance have the same meaning as in the toolbox GUI
# markers are the squares (column, row) with a dot, only for radon targets
# partial: the target is cut off by the border of all images except COMPLETE_IMAGE
Dataset = namedtuple(
    "Dataset",
    "pattern width height distance cameras stereo markers partial",
    defaults=(None, (), False),
)

# almost parallel optical axes
PARALLEL = Stereo(
    cv2.Rodrigues(np.array([0.01, -0.06, 0.02]))[0], np.array([[-80.0], [5.0], [3.0]])
)
# The optical axes intersect: the second camera is 30 degrees to the side of
# the first one, slightly rolled, and looks at the same point in 400 mm.
CONVERGING_R = cv2.Rodrigues(np.array([0.08, -0.5, 0.12]))[0]
CONVERGING = Stereo(CONVERGING_R, (np.eye(3) - CONVERGING_R) @ np.array([[0.0], [0.0], [400.0]]))
# the three dots which OpenCV expects near the center of a radon target
RADON_MARKERS = ((5, 3), (5, 4), (6, 4))

DATASETS = {
    "chessboard_640x480": Dataset(
        "Chessboard", 9, 6, 50.0, [Camera((640, 480), 700.0, 705.0, 6.0, -4.0)]
    ),
    "chessboard_1280x720": Dataset(
        "Chessboard", 9, 6, 50.0, [Camera((1280, 720), 1100.0, 1100.0, -8.0, 5.0)]
    ),
    "chessboard_600x600": Dataset(
        "Chessboard", 9, 6, 50.0, [Camera((600, 600), 650.0, 650.0, 25.0, -20.0)]
    ),
    "asymmetric_640x480": Dataset(
        "Asymmetric Grid", 9, 4, 100.0, [Camera((640, 480), 650.0, 650.0, 4.0, 3.0)]
    ),
    "symmetric_800x600": Dataset(
        "Symmetric Grid", 7, 6, 50.0, [Camera((800, 600), 850.0, 855.0, -5.0, 6.0)]
    ),
    "stereo_640x480_320x240": Dataset(
        "Chessboard",
        9,
        6,
        50.0,
        [Camera((640, 480), 700.0, 700.0, 5.0, -3.0), Camera((320, 240), 350.0, 350.0, -2.0, 3.0)],
        PARALLEL,
    ),
    "radon_1280x720": Dataset(
        "Radon Chessboard",
        14,
        9,
        17.0,
        [Camera((1280, 720), 1100.0, 1105.0, 7.0, -6.0)],
        None,
        RADON_MARKERS,
    ),
    "stereo_radon_converging": Dataset(
        "Radon Chessboard",
        14,
        9,
        17.0,
        [Camera((640, 480), 700.0, 700.0, 4.0, -5.0), Camera((640, 480), 660.0, 665.0, -6.0, 3.0)],
        CONVERGING,
        RADON_MARKERS,
    ),
    "radon_partial_1280x720": Dataset(
        "Radon Chessboard",
        14,
        9,
        17.0,
        [Camera((1280, 720), 1100.0, 1105.0, 7.0, -6.0)],
        None,
        RADON_MARKERS,
        True,
    ),
    "stereo_radon_partial": Dataset(
        "Radon Chessboard",
        14,
        9,
        17.0,
        [Camera((640, 480), 700.0, 700.0, 4.0, -5.0), Camera((640, 480), 660.0, 665.0, -6.0, 3.0)],
        CONVERGING,
        RADON_MARKERS,
        True,
    ),
}
N_IMAGES = 8
# the only image of a partial dataset which shows the complete target
COMPLETE_IMAGE = 2


def camera_matrix(camera):
    """Return the true 3x3 camera matrix."""
    w, h = camera.size
    return np.array(
        [
            [camera.fx, 0, (w - 1) / 2 + camera.dx],
            [0, camera.fy, (h - 1) / 2 + camera.dy],
            [0, 0, 1.0],
        ]
    )


def distortion(quality):
    """Return the true distortion coefficients (k1, k2, p1, p2, k3)."""
    if quality == "perfect":
        return np.zeros(5)
    return np.array([-0.12, 0.04, 0.0005, -0.0005, 0.0])


def feature_points(dataset):
    """Return the pattern features in mm on the target plane."""
    if dataset.pattern == "Asymmetric Grid":
        return np.array(
            [
                [i * dataset.distance / 2, j * dataset.distance + i % 2 * dataset.distance / 2]
                for i in range(dataset.width)
                for j in range(dataset.height)
            ]
        )
    return np.array(
        [
            [i * dataset.distance, j * dataset.distance]
            for i in range(dataset.width)
            for j in range(dataset.height)
        ]
    )


def draw_target(dataset, scale=3.0):
    """Draw the target from the front.

    Returns the image, its scale (pixel per mm) and the position (mm) of
    its upper left corner on the target plane.
    """
    points = feature_points(dataset)
    is_chessboard = "Chessboard" in dataset.pattern
    if dataset.markers:
        # small squares, keep the resolution of the other targets
        scale *= 3
    if dataset.partial:
        # near to the camera, the edges of the squares are exactly between two pixels
        scale = 10.0
    # chessboards need one more square and a white border around the corners
    border = dataset.distance * (1.6 if is_chessboard else 0.7)
    origin = points.min(axis=0) - border
    w, h = np.ceil((points.max(axis=0) + border - origin) * scale).astype(int)
    if is_chessboard:
        x = (np.arange(w) + 0.5) / scale + origin[0]
        y = (np.arange(h) + 0.5) / scale + origin[1]
        i = np.floor(x / dataset.distance).astype(int)
        j = np.floor(y / dataset.distance).astype(int)
        inside = ((i >= -1) & (i < dataset.width))[None, :] & ((j >= -1) & (j < dataset.height))[
            :, None
        ]
        black = (i[None, :] + j[:, None]) % 2 == 0
        if dataset.markers:
            # position relative to the center of the square, in squares
            u = (x / dataset.distance - i - 0.5)[None, :]
            v = (y / dataset.distance - j - 0.5)[:, None]
            # the outer squares are round on the outside
            cap = (
                (i == -1) & (u < 0)
                | (i == dataset.width - 1) & (u > 0)
                | (j == -1)[:, None] & (v < 0)
                | (j == dataset.height - 1)[:, None] & (v > 0)
            )
            inside = inside & (~cap | (u**2 + v**2 < 0.25))
            for column, row in dataset.markers:
                dot = (i == column)[None, :] & (j == row)[:, None] & (u**2 + v**2 < 0.17**2)
                black = black ^ dot
        image = np.where(inside & black, 0, 255).astype(np.uint8)
    else:
        image = np.full((h, w), 255, np.uint8)
        radius = int(round(dataset.distance * scale * (0.2 if "Asym" in dataset.pattern else 0.3)))
        for p in points:
            # drawing coordinates refer to pixel centers, 4 fractional bits
            c = np.round(((p - origin) * scale - 0.5) * 16).astype(int)
            cv2.circle(image, (int(c[0]), int(c[1])), radius * 16, 0, -1, cv2.LINE_AA, 4)
    return image, scale, origin


def render(target, camera, dist, r, t):
    """Render the target as seen from the camera."""
    image, scale, origin = target
    w, h = camera.size
    s = SUPERSAMPLING
    u, v = np.meshgrid((np.arange(w * s) + 0.5) / s - 0.5, (np.arange(h * s) + 0.5) / s - 0.5)
    pixels = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(pixels, camera_matrix(camera), dist)
    # intersect the rays with the target plane z = 0
    to_plane = np.linalg.inv(np.column_stack([r[:, 0], r[:, 1], t.ravel()]))
    plane = cv2.perspectiveTransform(rays, to_plane).reshape(h * s, w * s, 2)
    maps = ((plane - origin) * scale - 0.5).astype(np.float32)
    big = cv2.remap(
        image,
        maps[..., 0],
        maps[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)


def degrade(image, rng):
    """Add uneven illumination, blur and noise."""
    h, w = image.shape
    light = np.linspace(0.8, 1.0, w)[None, :] * np.linspace(1.0, 0.9, h)[:, None]
    result = (image * 0.8 + 25) * light
    result = cv2.GaussianBlur(result, (0, 0), 0.7)
    result += rng.normal(0, 2.5, image.shape)
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def poses(name, quality, n_images=N_IMAGES):
    """Return the target poses [(R, t), ...], visible for all cameras.

    Partial datasets show at least the markers and a part of the corners.
    """
    dataset = DATASETS[name]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    points = feature_points(dataset)
    points = np.column_stack([points, np.zeros(len(points))])
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    extent = np.ptp(points, axis=0)
    first = dataset.cameras[0]
    nearest = max(extent[0] * first.fx / first.size[0], extent[1] * first.fy / first.size[1])
    result = []
    while len(result) < n_images:
        cut_off = dataset.partial and len(result) != COMPLETE_IMAGE
        distances, moved = ((0.6, 1.1), 0.4) if cut_off else ((1.4, 1.9), 0.15)
        r = cv2.Rodrigues(rng.uniform(-1, 1, 3) * [0.5, 0.5, 0.2])[0]
        z = nearest * rng.uniform(*distances)
        shift = rng.uniform(-moved, moved, 2) * first.size / np.array([first.fx, first.fy]) * z
        t = np.array([[shift[0]], [shift[1]], [z]]) - r @ center[:, None]
        visible = True
        for j, camera in enumerate(dataset.cameras):
            rj, tj = camera_pose(dataset, r, t, j)
            p = cv2.projectPoints(points, rj, tj, camera_matrix(camera), distortion(quality))[
                0
            ].reshape(-1, 2)
            margin = 0.06 * camera.size[0]
            inside = np.all((p > margin) & (p < np.array(camera.size) - margin), axis=1)
            if cut_off:
                inside = inside.reshape(dataset.width, dataset.height)
                markers = [inside[c : c + 2, r : r + 2].all() for c, r in dataset.markers]
                visible &= bool(all(markers) and 0.3 < inside.mean() < 0.9)
            else:
                visible &= bool(inside.all())
        if visible:
            result.append((r, t))
    return result


def camera_pose(dataset, r, t, camera_index):
    """Convert a target pose from the first to the given camera."""
    if camera_index == 0:
        return r, t
    return dataset.stereo.R @ r, dataset.stereo.R @ t + dataset.stereo.T


def dataset_folders(name, quality, output=EXAMPLES):
    """Return the image folder of each camera."""
    return [
        os.path.join(output, quality, name, "cam%d" % (j + 1))
        for j in range(len(DATASETS[name].cameras))
    ]


def generate(name, quality, output=EXAMPLES, n_images=N_IMAGES):
    """Create all images of a dataset and return the folder per camera."""
    dataset = DATASETS[name]
    target = draw_target(dataset)
    rng = np.random.default_rng(1)
    folders = dataset_folders(name, quality, output)
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    for i, (r, t) in enumerate(poses(name, quality, n_images)):
        for j, camera in enumerate(dataset.cameras):
            image = render(target, camera, distortion(quality), *camera_pose(dataset, r, t, j))
            if quality == "imperfect":
                image = degrade(image, rng)
            path = os.path.join(folders[j], "img_%02d.png" % i)
            # never leave incomplete images, tests can run at the same time
            temporary = "%s.%d.tmp" % (path, os.getpid())
            with open(temporary, "wb") as f:
                f.write(cv2.imencode(".png", image)[1].tobytes())
            os.replace(temporary, path)
    return folders


def generator_version():
    """Return a hash of this file, independent of its formatting and comments."""
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        return hashlib.sha256(ast.dump(ast.parse(f.read())).encode()).hexdigest()


def create(name, quality, output, update):
    """Create a dataset, with update only when it is missing or outdated.

    Returns:
        bool: Whether the images were created.
    """
    path = os.path.join(output, quality, name, ".version")
    version = generator_version()
    if update and os.path.isfile(path):
        with open(path) as f:
            if f.read() == version:
                return False
    generate(name, quality, output)
    # written at last, so interrupted datasets are created again
    with open(path, "w") as f:
        f.write(version)
    return True


def read_image(path):
    """Read an image in gray scale."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError("could not read " + path)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quality", choices=QUALITIES + ("both",), default="both")
    parser.add_argument("--output", default=EXAMPLES)
    parser.add_argument(
        "--update", action="store_true", help="keep images created by the same generator"
    )
    args = parser.parse_args()
    qualities = QUALITIES if args.quality == "both" else (args.quality,)
    with ProcessPoolExecutor(max((os.cpu_count() or 1) // 2, 1)) as pool:
        jobs = {
            (quality, name): pool.submit(create, name, quality, args.output, args.update)
            for quality in qualities
            for name in DATASETS
        }
        for (quality, name), job in jobs.items():
            state = "created" if job.result() else "up to date"
            print("%s: %s" % (os.path.join(args.output, quality, name), state))


if __name__ == "__main__":
    main()
