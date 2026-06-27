SYSTEMS = ["B1", "B2"]

# PHI_FOLD_MECHANISMS = (
#     (2,),
#     (1, 2, 3),
#     (8,),
#     (12,),
#     (1, 2, 3, 4, 5, 6),
# )

all_off = (0, 0, 0, 0, 0, 0, 0, 0) + (0, 0, 0, 0) + (0,) + (0, 0, 0, 0, 0, 0, 0, 0)

segment0 = (0, 0, 0, 0, 1, 1, 1, 0) + (0, 0, 0, 1) + (1,) + (0, 0, 0, 0, 1, 1, 1, 0)
segment1 = (0, 1, 1, 1, 0, 0, 1, 1) + (1, 0, 0, 0) + (1,) + (0, 1, 1, 1, 0, 0, 1, 1)
segment2 = (0, 0, 1, 1, 1, 0, 0, 1) + (0, 1, 0, 0) + (1,) + (0, 0, 1, 1, 1, 0, 0, 1)
segment3 = (0, 0, 0, 0, 1, 1, 1, 0) + (0, 0, 0, 1) + (1,) + (0, 0, 0, 0, 1, 1, 1, 0)
two_segment1 = (0, 1, 0, 0, 1, 1, 1, 0) + (0, 0, 0, 1) + (1,) + (0, 0, 0, 0, 1, 1, 1, 0)

noise1 = (1, 1, 0, 0, 1, 0, 1, 0) + (0, 0, 0, 0) + (0,) + (1, 1, 0, 0, 1, 0, 1, 0)
noise2 = (0, 0, 1, 0, 1, 0, 0, 1) + (0, 0, 0, 0) + (0,) + (0, 0, 1, 0, 1, 0, 0, 1)


PHI_FOLD_MECHANISMS = {
    "B1": [
        (all_off, (9,)),  # J
        (all_off, (1, 2, 3)),  # BCD
        (segment1, (8,)),  # I
        (segment1, (1, 2, 3)),  # BCD
    ]
}

STATES_BY_FIGURE = {
    # CONCEPTUAL
    "3.0": {
        "phi": {
            "B1": [
                all_off,
                segment0,
                segment3,
                segment1,
                segment2,
                noise1,
                noise2,
            ],
        },
        "perception": {
            "B1": [
                segment1,
                segment2,
                noise1,
                noise2,
            ],
        },
    },
    # UNFOLDING
    "3.1": {
        "phi": {
            "B1": [
                all_off,
            ],
        },
    },
    # TRIGGERING
    "3.2": {
        "phi": {
            "B1": [
                segment1,
            ],
        },
        "perception": {
            "B1": [
                segment1,
            ],
        },
    },
    # PERCEPTION
    # Perceptual richness measures the portion of a PHI-structure triggered by a
    # stimulus
    "3.3": {
        "phi": {
            "B1": [
                segment1,
            ],
        },
        "perception": {
            "B1": [
                segment1,
            ],
        },
    },
    # MEANINGFULNESS
    # Perceptual richness varies with different stimuli and quantifies their
    # meaningfulness
    "3.4": {
        "perception": {
            "B1": [segment1, segment2, noise2],
        },
        "phi": {
            "B1": [segment1, segment2, noise2],
        },
    },
    # INTERPRETATION
    # The same stimulus can trigger different perceptions in different systems:
    # every perception is an interpretation
    "3.5": {
        "phi": {
            "B1": [segment1],
            "B2": [segment1],
        },
        "perception": {
            "B1": [segment1],
            "B2": [segment1],
        },
    },
    # REPRESENTATION
    # Perceptual richness may or may not represent causal features of an
    # environment, but is likely to do so under adaptive constraints
    "3.6": {
        "perception": {
            "B1": [segment1],
            "B2": [segment1],
        },
    },
    # DIFFERENTIATION
    # Perceptual differentiation measures the variety of PHI-structures triggered by
    # a typical sequence of stimuli sampled from an environment
    "3.7": {
        "phi": {
            "B1": [segment1, segment2],
            "B2": [],
        },
        "perception": {
            "B1": [segment1, segment2],
            "B2": [],
        },
    },
    # MATCHING
    # Perceptual differentiation varies with different environments and quantifies
    # their meaningfulness. Under adaptive constraints, it reflects the matching
    # between intrinsic meanings and causal features of an environment
    "3.8": {
        # Line plot; no phi structures plotted
        "perception": {
            "B1": [],
            "B2": [],
        }
    },
    # GENERATIVE POWER
    # Differentiation capacity measures the variety of Φ-structures that can be
    # specified by a complex. Under adaptive constraints, it reflects its generative
    # power
    # "3.9": {
    #     "perception": {
    #         "B1": [],
    #         "B2": [],
    #     }
    # },
}


def collect_states(system, value):
    states = set()
    for value_to_state in STATES_BY_FIGURE.values():
        states.update(value_to_state.get(value, {}).get(system, []))
    return sorted(states)


def get_all_states():
    """{system: {value: [all states]}}"""

    dct = {
        system: {
            value: collect_states(system, value)
            for value in ["phi", "perception", "triggering", "phi_fold"]
        }
        for system in SYSTEMS
    }

    # from .load import load_pickle, get_full_state
    # from .paths import get_path
    # samples = load_pickle(get_path("ENVIRONMENT_SAMPLES"))
    # for states in samples.values():
    #     for system in dct:
    #         full_states = set(
    #             get_full_state(state, get_path("PERCEPTUAL_ANALYSES", system=system))
    #             for state in states
    #         )
    #         dct[system]["perception"] = set(dct[system]["perception"]) | set(
    #             full_states
    #         )

    return dct


def get_all_states_by_system():
    """{system: [all states]}"""
    all_states = get_all_states()
    return {
        system: sorted(set.union(*map(set, all_states[system].values())))
        for system in SYSTEMS
    }
