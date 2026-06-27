# utils.py

from typing import Callable

from toolz import sliding_window

import pyphi

from matching.utils.common import load_pickle
from matching_figures.paths import get_path

_INPUT_STATES = tuple(pyphi.utils.all_states(8))


def get_input_states():
    """Return all input states."""
    return _INPUT_STATES


def get_input_state(state):
    """Return the input state from a full substrate state."""
    # NOTE: The input indices are at the end
    return state[-8:]


def get_system_state(state):
    """Return the input state from a full substrate state."""
    # NOTE: The input indices are at the end
    return state[:-8]


def is_segment(state):
    """Return whether the given state is a segment."""
    segments = load_pickle(get_path("PATTERN_SELECTION", system="B1"))
    return any(s in segments for s in sliding_window(5, get_input_state(state)))


def is_centered_odd(state):
    """Return whether the given state is a 'centered odd' stimulus."""
    centered_odds = load_pickle(get_path("PATTERN_SELECTION", system="B2"))
    return any(s in centered_odds for s in sliding_window(5, get_input_state(state)))


def is_1_segment(state):
    """Return whether the given state is a 2-segment."""
    return any(s == (0, 0, 1, 0, 0) for s in sliding_window(5, get_input_state(state)))


def is_2_segment(state):
    """Return whether the given state is a 2-segment."""
    return _is_n_segment(state, 2)


def is_3_segment(state):
    """Return whether the given state is a 3-segment."""
    return _is_n_segment(state, 3)


def _is_n_segment(state, n):
    """Return whether the given state is a n-segment."""
    segments = [
        segment
        for segment in load_pickle(get_path("PATTERN_SELECTION", system="B1"))
        if sum(segment) == n
    ]
    return any(s in segments for s in sliding_window(5, get_input_state(state)))


def indicator(system):
    match system:
        case "B1":
            return is_segment
        case "B2":
            return is_centered_odd
        case _:
            raise ValueError(f"Unknown system: {system}")


def max_value(structure, attr_or_func="phi"):
    """Return the max value across all components of a PhiStructure."""
    if isinstance(attr_or_func, Callable):
        func = attr_or_func
    else:
        func = lambda x: getattr(x, attr_or_func)
    return max(map(func, structure.components))


def get_triggering_coefficient(distinction):
    return distinction.triggering_coefficient.value
