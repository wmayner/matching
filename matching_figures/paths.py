from pathlib import Path

# Global switch
SYSTEM = "B2"

_LOAD_DIR = Path("data")
# Optional local-disk override for `_LOAD_DIR` (faster on some setups). Unused by
# default; point it at a local copy of `data/` if loading is a bottleneck.
_FAST_LOAD_DIR = Path("fast-data")

_FIGURE_DIR = Path("figures")


_LOAD_DIR_SYSTEM_DEPENDENT_PATHS = {
    "UNITS": "units.pkl",
    "SUBSTRATE": "substrate.pkl",
    "TRIGGERED_TPM": "triggered_tpm__tau-5.pkl",
    "DYNAMIC_TPM": "dynamic_tpm.pkl",
    "DYNAMICS_SAMPLE": "dynamics_sample.pkl",
    "SYSTEM": "systems",
    "DISTINCTIONS": "distinctions",
    "UNFILTERED_STRUCTURE": "structures",
    "STRUCTURE": "structures__filtered-relations",
    "PERCEPTUAL_ANALYSES": "perceptual_analyses",
    "MATCHING_RESULTS": "matching_results",
    # States of the system that are triggered by each input state after percolation
    "TRIGGERED_STATES": "triggered_states.pkl",
    # Patterns that the system is selective to
    "PATTERN_SELECTION": "pattern_selection.pkl",
}

_LOAD_DIR_SYSTEM_INDEPENDENT_PATHS = {
    "EMBEDDING_UMAP": "embedding_umap.pkl",
    "EMBEDDING_FORCE": "embedding_force.pkl",
    "CMAX_PHI": "cmax_phi.pkl",
    "CMAX_PERCEPTION": "cmax_perception.pkl",
    "CMAX_TRIGGERING_COEFFICIENT": "cmax_triggering_coefficient.pkl",
    "PERCEPTION_VALUES": "perception_values.pkl",
    # Figure 3.8
    # ------------------------------------------------------------------------
    # Samples drawn from each environment for Differentiation figure
    "ENVIRONMENT_SAMPLES_DIFFERENTIATION": "environment_samples_differentiation.pkl",
    # Samples drawn from each environment for Matching figure
    "ENVIRONMENT_SAMPLES_MATCHING": "environment_samples_matching.pkl",
    # Perception values for each state in the sample, for each (system, environment) pair
    "ENVIRONMENT_PERCEPTION_VALUES": "environment__perception_values.pkl",
    # Perceptual projections for the entire sample, for each (system, environment) pair
    "ENVIRONMENT_PROJECTIONS": "environment__projections.pkl",
    # The perception value of each perceptual projection
    "ENVIRONMENT_PROJECTION_PERCEPTION_VALUES": "environment__projection_perception_values.pkl",
    # ------------------------------------------------------------------------
}
_LOAD_DIR_SYSTEM_INDEPENDENT_PATHS["EMBEDDING"] = _LOAD_DIR_SYSTEM_INDEPENDENT_PATHS[
    "EMBEDDING_UMAP"
]

_FIGURE_DIR_SYSTEM_DEPENDENT_PATHS = {
    "STRUCTURE_PLOT_DIR": "structures",
    "PHI_FOLD_PLOT_DIR": "phi_folds",
}


def get_path(key, system=None):
    if system is None:
        system = SYSTEM
    if key in _LOAD_DIR_SYSTEM_DEPENDENT_PATHS:
        return _LOAD_DIR / system / _LOAD_DIR_SYSTEM_DEPENDENT_PATHS[key]
    if key in _LOAD_DIR_SYSTEM_INDEPENDENT_PATHS:
        return _LOAD_DIR / _LOAD_DIR_SYSTEM_INDEPENDENT_PATHS[key]
    if key in _FIGURE_DIR_SYSTEM_DEPENDENT_PATHS:
        return _FIGURE_DIR / system / _FIGURE_DIR_SYSTEM_DEPENDENT_PATHS[key]
    if key == "FIGURE_DIR":
        return _FIGURE_DIR
    raise ValueError(f"invalid key {key}")
