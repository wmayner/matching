# dynamics.py

"""Functions for dealing with a system's dynamics."""

import numpy as np
import pyphi
import quantecon as qe
from pyphi.network_generator import ising

from . import connectedness
from .model import Model


# Stationary distribution
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def stationary_distribution_sbs(sbs_tpm):
    """Return the stationary distribution(s) of a state-by-state TPM.

    Args:
        sbs_tpm: The state-by-state TPM.
        N: The number of nodes in the full network. This determines the shape
            of the returned distribution.

    Returns:
        np.ndarray: The stationary distribution, in multidimensional form.

    Raises:
        ValueError: If there is not exactly one stationary distribution.
    """
    stationary = qe.MarkovChain(sbs_tpm).stationary_distributions
    if stationary.shape[0] != 1:
        raise ValueError(
            f"Expected a single stationary distribution; got {stationary.shape[0]}"
        )
    return stationary.squeeze()


def stationary_distribution(tpm, nodes=()):
    """Get the stationary distribution for a given TPM."""
    if len(nodes) == 0:
        return stationary_distribution_sbs(pyphi.convert.sbn2sbs(tpm))

    else:
        N = tpm.shape[-1]
        not_nodes = set(range(N)) - set(nodes)

        tpm = pyphi.convert.sbn2sbs(
            pyphi.tpm.marginalize_out(not_nodes, tpm)[..., nodes].squeeze()
        )
        return stationary_distribution_sbs(tpm)


# Ising
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def flip_a_spin(spins, W, field, temperature, spin_to_flip, rng):
    """Randomly flip a spin according to the flip probability."""
    p = ising.probability(spins, W, field, temperature, spin_to_flip)
    if p > rng.random():
        return 1
    return -1


def metropolis(initial_spins, temperature, W, field, samples, flips_per_step, rng):
    """Simulate the Ising model with the Metropolis-Hastings algorithm."""
    spins = initial_spins
    # Start with the given spins
    data = [list(spins)]

    for i in range(samples):
        # Each Monte Carlo step consists in `flips_per_step` random spin moves
        # Choosing random spins to try to flip
        spins_to_flip = rng.integers(0, high=len(spins), size=flips_per_step)
        for spin_to_flip in spins_to_flip:
            a = flip_a_spin(spins, W, field, temperature, spin_to_flip, rng)
            spins[spin_to_flip] = a
        data.append(list(spins))

    return data


def ising_model(rng, W, samples=1000, temperature=1, field=0, flips_per_step=None):
    """Simulate a 1D Ising model with the Metropolis-Hastings algorithm.

    Args:
        rng (numpy.random.Generator): The random number generator to use for the simulation.
        W (np.ArrayLike): The weight matrix describing the model's connectivity.

    Keyword Arguments:
        samples (int): Number of samples to simulate.
        temperature (float or np.ArrayLike): The "temperature" of the environment. Determines
            the probability of accepting a spin flip. can be element specific.
        field (float or np.ArrayLike): Parameter mimicing the effect of an external magnetic
            field (potentially different for each spin). Biases spins to flip
            in one direction.
        flips_per_step (int): Number of spins that will attempt to flip in
            each time-step.

    Returns:
    """
    n = len(W)

    # forcing field parameter to have one value pr network element
    if isinstance(field, int) or isinstance(field, float):
        field *= np.ones((n, 1))

    # forcing temperature parameter to have one value pr network element
    if isinstance(temperature, int) or isinstance(temperature, float):
        temperature *= np.ones((n, 1))

    # Randomly initialize the state
    spins = rng.choice([-1, 1], size=n)

    if flips_per_step == None:
        flips_per_step = n

    # Burn-in period to get a representative initial condition
    burn_in_samples = n * 2
    initial_spins = metropolis(
        spins, temperature, W, field, burn_in_samples, flips_per_step, rng
    )[-1]

    # The actual simulation
    data = metropolis(
        initial_spins, temperature, W, field, samples, flips_per_step, rng
    )

    return data


# Simulation
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def simulate_model_fixed_input(
    model, input_indices, input_state, seed_state=None, tau=10
):
    system_indices = tuple(set(model.node_indices) - set(input_indices))

    if seed_state is None:
        current_state = (0,) * len(system_indices)
    else:
        current_state = seed_state

    # Store previously seen transitions to avoid recomputation
    transitions = dict()

    for _ in range(tau):
        model = Model(model.params, state=input_state + current_state)
        next_state = transitions.get(current_state)
        if next_state is None:
            distribution = connectedness.get_input_constrained_system_distribution(
                model,
                input_indices,
                input_state,
                tau=0,
            )
            next_state = pyphi.convert.le_index2state(
                np.argmax(distribution), len(system_indices)
            )
            transitions[current_state] = next_state
        if current_state == next_state:
            # Limit cycle; can return immediately
            break
        current_state = next_state

    return input_state + current_state


def get_percolated_state(
    model, input_indices, input_state, tau=10, input_constrained_tpm=None
):
    """Get the percolated state of the system given an input state.

    Args:
        network (pyphi.Network): A network object from PyPhi.
        input_indices (tuple): The indices in the network of the input array
            elements.
        input_state (tuple[int]): Tuple giving the state of the input array
        tau (int, optional): Number of time steps to clamp the input array and
            percolate the state through the system. Defaults to 10, but if set to 0
            then the stationary distribution is used.

    Returns:
        tuple: The state of the system that is maximally probable given the
        input array state.
    """
    if input_constrained_tpm is None:
        distribution = connectedness.get_input_constrained_system_distribution(
            model, input_indices, input_state, tau
        )
        index_max = np.argmax(distribution)
        return pyphi.convert.le_index2state(index_max, len(model.system_indices))
    else:
        return (
            input_constrained_tpm.loc[input_state]
            .loc[
                input_constrained_tpm.loc[input_state]
                == input_constrained_tpm.loc[input_state].max()
            ]
            .index[0]
        )
