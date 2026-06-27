# example.py

from functools import cached_property

import pandas as pd
import pyphi
from numpy.typing import ArrayLike

from . import MatchingAnalysis, triggered_tpm_to_dataframe
from .tpm import lagged_tpm_with_input_partially_clamped


def compute_triggered_tpm(
    tpm: ArrayLike,
    input_indices: tuple[int],
    system_indices: tuple[int],
    tau: int,
    tau_clamp: int,
    node_labels: pyphi.labels.NodeLabels,
    **parallel_kwargs,
) -> pd.DataFrame:
    tpm = lagged_tpm_with_input_partially_clamped(
        tpm=tpm,
        input_indices=input_indices,
        system_indices=system_indices,
        tau=tau,
        tau_clamp=tau_clamp,
        **parallel_kwargs,
    )
    return triggered_tpm_to_dataframe(
        tpm=tpm,
        input_indices=input_indices,
        system_indices=system_indices,
        node_labels=node_labels,
    )


class ExampleMatchingAnalysis(MatchingAnalysis):
    def __init__(self, *args, tau: int, tau_clamp: int, **kwargs):
        super().__init__(*args, **kwargs)
        # Time lag at which to evaluate triggering
        if tau <= 0 or not isinstance(tau, int):
            raise ValueError(
                f"tau must be a positive integer; got {tau=} of type {type(tau)}"
            )
        self.tau = tau
        # Time lag to use for clamping input for triggering
        if tau_clamp < 0 or not isinstance(tau_clamp, int) or tau_clamp > tau:
            raise ValueError(
                f"tau_clamp must be a nonnegative integer and <= tau; got {tau_clamp=} "
                f"of type {type(tau_clamp)} with {tau=}"
            )
        self.tau_clamp = tau_clamp

    def __repr__(self) -> str:
        return (
            super().__repr__()[:-1]
            + f", tau={self.tau!r}, tau_clamp={self.tau_clamp!r})"
        )

    def __eq__(self, other) -> bool:
        return (
            super().__eq__(other)
            and self.tau == other.tau
            and self.tau_clamp == other.tau_clamp
        )

    @cached_property
    def triggered_tpm(self) -> pd.DataFrame:
        """The TPM used to compute triggering coefficients."""
        return compute_triggered_tpm(
            tpm=self.tpm,
            input_indices=self.input_indices,
            system_indices=self.system_indices,
            tau=self.tau,
            tau_clamp=self.tau_clamp,
            node_labels=self.node_labels,
            **self.parallel_kwargs,
        )
