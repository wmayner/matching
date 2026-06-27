# utils/common.py

import pickle
import string
import time
from contextlib import contextmanager
from datetime import timedelta
from itertools import cycle
from pathlib import Path

import human_readable
import numpy as np
import pyphi
from pyphi.conf import fallback
from toolz import sliding_window
from tqdm.auto import tqdm

DEFAULT_LABELS = np.array(list(string.ascii_uppercase))
ALPHABET_ORDER = dict((letter, i) for i, letter in enumerate(string.ascii_uppercase))


def load_pickle(path):
    with open(path, mode="rb") as f:
        return pickle.load(f)


def to_pickle(obj, path):
    with open(Path(path).with_suffix(".pkl"), mode="wb") as f:
        pickle.dump(obj, f)
    return path


def optional_tqdm(iterable, progress=None, **kwargs):
    disable = not fallback(progress, pyphi.config.PROGRESS_BARS)
    return tqdm(iterable, disable=disable, **kwargs)


def substate(network_state, indices):
    if indices:
        if not isinstance(indices[0], int):
            raise ValueError("indices must be integers; maybe you passed labels?")
    return tuple(network_state[i] for i in indices)


def tuple_to_filename_str(state):
    return Path("".join(map(str, state)))


def filename_to_state(filename):
    return tuple(int(i) for i in Path(filename).stem)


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


@contextmanager
def timer(announce="", prefix="", end=" ", verbose=True):
    if not verbose:
        yield
        return
    if announce:
        print(prefix + announce, end=end)
    tick = time.time()
    try:
        yield
    finally:
        tock = time.time()
        elapsed_sec = human_readable.time_delta(timedelta(seconds=tock - tick))
        is_newline = "\n" in end
        print(
            f"{prefix if is_newline else ''}{'D' if is_newline else 'd'}one in {elapsed_sec}."
        )
