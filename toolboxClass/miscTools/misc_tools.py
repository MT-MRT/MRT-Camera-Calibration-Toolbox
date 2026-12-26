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


def set_number(variable, value, decimals=5):
    """Function to show a number with a variable, "-" when it is not available."""
    if value == 0 or value is None:
        variable.set("-")
    else:
        # always the same number of decimals, never 9e-05
        variable.set("%.*f" % (decimals, value))


def get_indices_to_average(rms, percentile=75):
    """Function to obtain array indices within percentile."""
    rms_max = np.percentile(rms, percentile)
    indices = [i for i, v in enumerate(rms) if v <= rms_max]
    return indices
