# utils.py

"""Utility functions."""

import pickle
import string
from itertools import cycle

import numpy as np
import pyphi
from pyphi.conf import fallback
from toolz import sliding_window
from tqdm.auto import tqdm

DEFAULT_LABELS = np.array(list(string.ascii_uppercase))
ALPHABET_ORDER = dict((letter, i) for i, letter in enumerate(string.ascii_uppercase))


def optional_tqdm(iterable, progress=None, **kwargs):
    if fallback(progress, pyphi.config.PROGRESS_BARS):
        return tqdm(iterable, **kwargs)
    return iter(iterable)


def load_pickle(path):
    with open(path, mode="rb") as f:
        return pickle.load(f)


def substate(network_state, indices):
    if indices:
        if not isinstance(indices[0], int):
            raise ValueError("indices must be integers; maybe you passed labels?")
    return tuple(network_state[i] for i in indices)


def is_contiguous(subset, layer_size, periodic=True):
    n = len(subset)
    jumps = 0
    i = 0
    for a, b in sliding_window(2, cycle(sorted(subset))):
        if i >= n:
            break
        if b - a not in [1, -(layer_size - 1)]:
            jumps += 1
        if (periodic and jumps > 1) or (not periodic and jumps):
            return False
        i += 1
    return True


