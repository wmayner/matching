# utils/math.py

import numpy as np


def signed_min(array, axis=1):
    """Return the element with the minimum absolute value.

    The sign of the result will be positive if all elements have the same
    sign and negative otherwise.
    """
    array = np.array(array)
    if array.ndim == 1:
        array = array.reshape(1, array.shape[0])
    minimum = np.abs(array).min(axis=axis)
    # Sign of the minimum is 1 when all signs are the same and 0 otherwise
    same_sign = np.all(np.sign(array) == np.sign(array[:, 0, np.newaxis]), axis=axis)
    sign = np.where(same_sign, 1.0, -1.0)
    return sign * minimum


def log_ratio(x, y):
    """Compute the base-2 log ratio.

    This is defined to be zero where x or y are zero.
    """
    result = np.log2(x / y)
    try:
        result[(y == 0) | (x == 0)] = 0
    except TypeError:
        pass
    return result
