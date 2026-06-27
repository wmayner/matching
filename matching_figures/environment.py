from collections import Counter

import numpy as np

from . import utils


# Map env name to boolean function indicating whether the state contains the
# environmental feature
FEATURES = {
    "segment": utils.is_segment,
    "one_segment": utils.is_1_segment,
    "two_segment": utils.is_2_segment,
    "three_segment": utils.is_3_segment,
    "centered_odd": utils.is_centered_odd,
    "noise": lambda x: False,
}

# Environment parameters
# _prs = [0.495, 0.614, 0.986, 0.668]
_prs = [0.9, 0.6, 0.9, 0.6]
PARAMS = {
    "segment": dict(
        pattern_to_probability=[
            ("two_segment", _prs[0]),
            ("three_segment", _prs[1]),
        ],
        noise=0.05,
    ),
    "centered_odd": dict(
        pattern_to_probability=[
            ("one_segment", _prs[2]),
            ("three_segment", _prs[3]),
        ],
        noise=0.05,
    ),
    "two_segment": dict(
        pattern_to_probability=[
            ("two_segment", 0.6),
            ("two_segment", 0.6),
        ],
        noise=0.05,
    ),
    "noise": dict(
        pattern_to_probability=[],
        noise=0.5,
    ),
}

# valid_positions, pattern
PATTERNS = {
    "one_segment": (list(range(2, 6)), [1]),
    "two_segment": (list(range(1, 6)), [1, 1]),
    "three_segment": (list(range(1, 5)), [1, 1, 1]),
}


def apply_pattern(sample, temporal_positions, spatial_positions, pattern, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    indices = np.where(temporal_positions)[0]
    for i in range(len(pattern)):
        sample[indices, spatial_positions[indices] + i] = pattern[i]
    return sample


def simulate(
    n,
    pattern_to_probability,
    noise=0.0,
    rng=None,
):
    if rng is None:
        rng = np.random.default_rng()

    n = int(n)

    # Noise background
    noise = np.array([1 - noise, noise])
    sample = rng.choice([0, 1], size=(n, 8), p=noise)

    # Nondeterministic generators
    for pattern_name, probability in pattern_to_probability:
        positions, pattern = PATTERNS[pattern_name]
        temporal_positions = rng.choice(
            [0, 1], size=n, p=np.array([1 - probability, probability])
        )
        spatial_positions = rng.choice(positions, size=n)
        sample = apply_pattern(
            sample,
            temporal_positions,
            spatial_positions,
            pattern,
        )
    return sample


def calculate_distribution_from_sample(sample):
    freqs = Counter([tuple(row) for row in sample])
    distribution = np.array([freqs[state] for state in utils.get_input_states()])
    distribution = distribution / distribution.sum()
    return distribution
