import itertools

import numpy as np
from numpy.random import permutation


def get_one_combination(n, r):
    """Function to calculate one possible combination given n and r."""
    for item in itertools.combinations(permutation(n), r):
        sample = list(item)
        sample.sort()
        return sample


def get_all_combinations(n, r):
    """Function to get all possible combinations given n and r."""
    samples = []
    for item in itertools.combinations(list(range(n)), r):
        item_s = list(item)
        item_s.sort()
        samples.append(item_s)
    return samples


def set_number(variable, value, decimals=5, available=None):
    """Function to show a number with a variable, "-" when it is not available.

    Args:
        variable: Variable to set.
        value: Number.
        decimals: Shown decimals, also for small numbers and zeros at the end.
        available: Whether the value was calculated, by default all except zero.
    """
    if available is None:
        available = value is not None and value != 0
    if not available:
        variable.set("-")
    else:
        # adding zero avoids -0.0
        variable.set("%.*f" % (decimals, round(float(value), decimals) + 0.0))


def rotation_to_euler(R):
    """Function to convert a rotation matrix to Euler angles.

    Args:
        R: 3x3 rotation matrix.

    Returns:
        numpy.ndarray: Angles around the fixed axes x, y and z in degrees, applied in
                       this order: R = Rz(z) Ry(y) Rx(x). With y = +-90 degrees only the
                       difference or sum of x and z is defined, z is set to zero.
    """
    cos_y = np.hypot(R[0][0], R[1][0])
    y = np.arctan2(-R[2][0], cos_y)
    if cos_y > 1e-6:
        x = np.arctan2(R[2][1], R[2][2])
        z = np.arctan2(R[1][0], R[0][0])
    else:
        x = np.arctan2(-R[1][2], R[1][1])
        z = 0.0
    return np.degrees([x, y, z])


def get_indices_to_average(rms, percentile=75):
    """Function to obtain array indices within percentile."""
    rms_max = np.percentile(rms, percentile)
    indices = [i for i, v in enumerate(rms) if v <= rms_max]
    return indices
