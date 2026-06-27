from os import PathLike
from pathlib import Path
from typing import Any, Iterable, Mapping

from tqdm.auto import tqdm

from matching import MatchingAnalysis
from matching.utils.common import (
    filename_to_state,
    load_pickle,
    timer,
    to_pickle,
    tuple_to_filename_str,
)

from .paths import get_path
from .utils import get_input_state

PERCEPTUAL_ANALYSIS_CACHE = dict()


def get_full_state(input_state, path):
    """Return the full substrate state given an input state and a path."""
    states = [
        state
        for state in map(filename_to_state, Path(path).glob("*.pkl"))
        if get_input_state(state) == tuple(input_state)
    ]
    if len(states) > 1:
        raise ValueError(
            f"Multiple states found with the same input state at `{path}`: {states}"
        )
    return states[0]


def load_data(
    path: PathLike,
    states: Iterable[tuple[int]] = None,
    data: Mapping[tuple[int], Any] = None,
    states_are_input_states: bool = False,
    verbose: int = 3,
):
    """Load data from a directory of state files."""
    if data is None:
        data = dict()
    path = Path(path)

    if states is None:
        states = list(map(filename_to_state, path.glob("*.pkl")))
    states = tqdm(states, desc="States", disable=not verbose)

    with timer(
        announce=f"Loading data from `{path}`...", verbose=verbose >= 2, end="\n"
    ):
        for state in states:
            full_state = (
                get_full_state(state, path) if states_are_input_states else state
            )
            if state not in data:
                with timer(
                    announce=f"Loading {state}... ",
                    prefix=" " * 4,
                    end="",
                    verbose=verbose >= 3,
                ):
                    data[state] = load_state_file(path, full_state)
            elif verbose >= 3:
                print(f"State {state} already loaded.")
    return data


def load_state_file(path: PathLike, state: tuple[int] | PathLike):
    """Load a state file."""
    global PERCEPTUAL_ANALYSIS_CACHE
    if path == get_path("PERCEPTUAL_ANALYSES"):
        if state in PERCEPTUAL_ANALYSIS_CACHE:
            return PERCEPTUAL_ANALYSIS_CACHE[state]
    data = _load_state_file(path, state)
    if path == get_path("PERCEPTUAL_ANALYSES"):
        PERCEPTUAL_ANALYSIS_CACHE[state] = data
    return data


def _load_state_file(path: PathLike, state: tuple[int] | PathLike):
    """Load a state file."""
    return load_pickle(_get_state_file_path(path, state))


def to_state_file(obj: Any, path: PathLike, state: tuple[int] | PathLike):
    """Write a state file."""
    return to_pickle(obj, _get_state_file_path(path, state))


def _get_state_file_path(path: PathLike, state: tuple[int] | PathLike):
    if isinstance(state, tuple):
        state = tuple_to_filename_str(state)
    return Path(path, state).with_suffix(".pkl")


def find_missing_and_extra(states, path_key, system="B1"):
    """Find missing & extra state files."""
    existing = set(
        map(filename_to_state, get_path(path_key, system=system).glob("*.pkl"))
    )
    missing = set(states) - existing
    extra = existing - set(states)
    return missing, extra


def load_matching_analysis(
    system, states, node_indices, system_indices, node_labels, verbose=2, **kwargs
):
    """Return a MatchingAnalysis object for the given states."""
    # NOTE: We don't need to load phi structures as long as we have a
    # pre-computed perceptual analysis for each state
    triggered_tpm = load_pickle(get_path("TRIGGERED_TPM", system=system))
    if "perceptual_analyses" not in kwargs:
        perceptual_analyses = load_data(
            get_path("PERCEPTUAL_ANALYSES", system=system),
            states,
            dict(),
            verbose=verbose,
        )
        # Perceptual analyses keys must be input states
        kwargs["perceptual_analyses"] = {
            get_input_state(state): perceptual_analysis
            for state, perceptual_analysis in perceptual_analyses.items()
        }
    return MatchingAnalysis(
        triggered_tpm=triggered_tpm,
        node_indices=node_indices,
        system_indices=system_indices,
        node_labels=node_labels,
        phi_structures=None,
        **kwargs,
    )
