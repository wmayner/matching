# tpm.py

"""Functions for dealing with TPMs."""

import numpy as np
import pyphi
from numpy.typing import ArrayLike
from pyphi.tpm import ExplicitTPM

from . import utils


def lagged_tpm_with_input_partially_clamped(
    tpm: ExplicitTPM,
    input_indices: tuple[int],
    system_indices: tuple[int],
    tau: int,
    tau_clamp: int,
    **parallel_kwargs,
):
    input_states = pyphi.utils.all_states(len(input_indices))
    return ExplicitTPM(
        utils.parallel.doublestarmap(
            lagged_distribution_with_input_partially_clamped,
            [
                dict(
                    input_state=input_state,
                    tpm=tpm,
                    input_indices=input_indices,
                    system_indices=system_indices,
                    tau=tau,
                    tau_clamp=tau_clamp,
                )
                for input_state in input_states
            ],
            **parallel_kwargs,
        )
    )


def lagged_distribution_with_input_noised(
    tpm: tuple[int],
    input_indices: tuple[int],
    system_indices: tuple[int],
    tau: int,
) -> ArrayLike:
    """Return the tau-lagged distribution with inputs noised."""
    return lagged_distribution_with_input_partially_clamped(
        tpm=tpm,
        input_indices=input_indices,
        system_indices=system_indices,
        input_state=None,
        tau=tau,
        tau_clamp=0,
    )


def lagged_distribution_with_input_clamped(
    input_state: tuple[int],
    tpm: tuple[int],
    input_indices: tuple[int],
    system_indices: tuple[int],
    tau_clamp: int,
) -> ArrayLike:
    """Return the tau-lagged distribution with inputs clamped for all timesteps."""
    return lagged_distribution_with_input_partially_clamped(
        input_state=input_state,
        tpm=tpm,
        input_indices=input_indices,
        system_indices=system_indices,
        tau=tau_clamp,
        tau_clamp=tau_clamp,
    )


def lagged_distribution_with_input_partially_clamped(
    input_state: tuple[int],
    tpm: tuple[int],
    input_indices: tuple[int],
    system_indices: tuple[int],
    tau: int,
    tau_clamp: int,
) -> ArrayLike:
    """Return the distribution over system states conditioned on an input state.

    Input is clamped for `tau_clamp` timesteps, then noised for the remainder,
    for a total of `tau` timesteps.

    Arguments:
        model (Model): The model to consider
        input_state (tuple): The state of the nodes in the input array
        tau (int): The number of timesteps over which to run the system.
        tau_clamp (int): The number of timesteps to clamp the input.

    Returns:
        np.ndarray: A 1D array containing probabilities for each state of the system.
    """
    # Get TPM from t = 0 to t = tau_clamp
    if tau_clamp:
        if len(input_state) != len(input_indices):
            raise ValueError(
                "input_state must have the same length as the model "
                f"input indices; got input_state={input_state} with "
                f"{len(input_indices)} input elements"
            )
        clamped_tpm = tpm_with_input_clamped(
            input_state, tpm, input_indices, system_indices
        )
        clamped_tpm = lagged_tpm(clamped_tpm, tau_clamp)
    else:
        clamped_tpm = np.eye(2 ** len(system_indices))

    # Get TPM from t = tau_clamped to t = tau
    tau_noised = tau - tau_clamp
    if tau_noised:
        noised_tpm = tpm_with_input_noised(tpm, input_indices, system_indices)
        noised_tpm = lagged_tpm(noised_tpm, tau_noised)
    else:
        noised_tpm = np.eye(2 ** len(system_indices))

    # Left-multiply clamped by noised TPMs to get the TPM from t to t+tau
    tpm = np.matmul(clamped_tpm, noised_tpm)
    # Average over system states at t to get a distribution at t+tau (since we
    # want to ignore the initial state of the system)
    return tpm.mean(axis=0)


def lagged_tpm(tpm: ArrayLike, tau: int) -> ArrayLike:
    """Return the state-by-state TPM from t to t+tau.

    Args:
        tpm (ArrayLike): the TPM from t to t+1.
    """
    if not tpm.is_state_by_state():
        # Convert to state-by-state TPM
        tpm = pyphi.convert.sbn2sbs(np.squeeze(tpm._tpm))
    return np.linalg.matrix_power(tpm, tau)


def tpm_with_input_clamped(
    input_state: tuple[int],
    tpm: ExplicitTPM,
    input_indices: tuple[int],
    system_indices: tuple[int],
) -> ArrayLike:
    """Return the 1-timestep TPM with inputs conditioned in a particular state.

    The TPM is over the system indices.
    """
    # Condition TPM on input
    conditioned_tpm = tpm.condition_tpm(dict(zip(input_indices, input_state)))
    # Ignore input in the resulting TPM
    return conditioned_tpm[..., sorted(system_indices)]


def tpm_with_input_noised(
    tpm: ExplicitTPM, input_indices: tuple[int], system_indices: tuple[int]
) -> ArrayLike:
    """Return the 1-timestep TPM with inputs noised."""
    marginalized_tpm = tpm.marginalize_out(tuple(input_indices))
    # Ignore input in the resulting TPM
    return marginalized_tpm[..., sorted(system_indices)]


def lagged_distribution_with_elements_clamped(
    tpm: ArrayLike,
    clamped_indices: tuple[int],
    clamped_state: tuple[int],
    tau_clamp: int,
) -> ArrayLike:
    """Return the tau-lagged distribution with certain elements clamped for all
    timesteps.

    The distribution will be over state of all noes.
    """
    num_elements = int(np.log2(tpm.shape[0]))
    clamp = clamping_vector(clamped_state, clamped_indices, num_elements)
    distribution = clamp
    for _ in range(tau_clamp):
        distribution = np.matmul(distribution, tpm)
        distribution = apply_clamp_to_distribution(clamp, distribution)
    return distribution


def apply_clamp_to_distribution(
    clamping_vector: ArrayLike, distribution: ArrayLike
) -> ArrayLike:
    return normalize(clamping_vector * distribution)


def clamping_vector(
    input_state: tuple[int],
    input_indices: tuple[int],
    num_elements: int,
) -> ArrayLike:
    """Return a vector that clamps the given input indices into the given state."""
    vector = np.zeros([2] * num_elements)
    idx = np.array([slice(None)] * num_elements)
    idx[list(input_indices)] = input_state
    vector[tuple(idx)] = 1
    return normalize(pyphi.distribution.flatten(vector))


def normalize(array: ArrayLike) -> ArrayLike:
    """Normalize an array so that it sums to 1."""
    return array / array.sum()
