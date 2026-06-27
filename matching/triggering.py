# triggering.py

"""Functions for computing triggering coefficients and triggered states."""

from functools import cached_property, total_ordering
from typing import Iterable, Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyphi
from numpy.typing import ArrayLike
from pyphi.models.pandas import ToDictMixin, ToPandasMixin
from pyphi.tpm import ExplicitTPM
from toolz import sliding_window

from . import utils


@total_ordering
class TriggeringCoefficient(ToDictMixin, ToPandasMixin):
    """Ratio of connectedness (pointwise mutual information given by sensory
    interface about the mechanism) to maximum connectedness:

        log(p / q) / log(1 / q)

    Where p is the probability of the mechanism state given the sensory
    interface, and q is the marginal probability of the mechanism state.
    """

    def __init__(
        self,
        subset: tuple[str],
        subset_state: tuple[int],
        triggered_tpm: pd.DataFrame,
        full_input_state: tuple[int],
        marginal_distribution: Optional[pd.Series] = None,
        marginal_pr: Optional[float] = None,
        input_subset: Optional[tuple[str]] = None,
    ) -> None:
        self.subset = subset
        self.subset_state = subset_state

        if marginal_distribution is None and marginal_pr is None:
            raise ValueError(
                "must provide either `marginal_distribution` or `marginal_pr`"
            )
        if marginal_pr is not None:
            self.marginal_pr = marginal_pr
        else:
            self.marginal_pr = compute_marginal_pr(
                target_subset=self.subset,
                target_subset_state=self.subset_state,
                marginal_distribution=marginal_distribution,
            )

        self.input_subset = input_subset
        if input_subset is not None:
            full_input_state = dict(zip(triggered_tpm.index.names, full_input_state))
            self.input_state = tuple(full_input_state[u] for u in input_subset)
            triggered_tpm = marginalize(triggered_tpm, input_subset, axis="columns")
        else:
            self.input_subset = triggered_tpm.index.names
            self.input_state = full_input_state

        self.conditional_pr = compute_conditional_pr(
            system_subset=self.subset,
            system_subset_state=self.subset_state,
            tpm=triggered_tpm,
            input_state=self.input_state,
        )

    @cached_property
    def value(self):
        """The triggering coefficient."""
        # Assumes uniform distribution over sensory interface composed of binary units
        mechanism_information = -np.log2(self.marginal_pr)
        return self.connectedness / mechanism_information

    @cached_property
    def connectedness(self) -> float:
        return utils.math.log_ratio(self.conditional_pr, self.marginal_pr)

    def __lt__(self, other) -> bool:
        """Compare based on connectedness values, for maximizing connectedness."""
        return self.connectedness < other.connectedness

    def to_dict(self):
        dct = super().to_dict()
        dct["connectedness"] = self.connectedness
        dct["value"] = self.value
        return dct

    def __repr__(self) -> str:
        return self.__class__.__name__ + f"({self.value})"


class TriggeringCoefficientMax(TriggeringCoefficient):
    @classmethod
    def compute(
        cls,
        subset: tuple[str],
        subset_state: tuple[int],
        triggered_tpm: pd.DataFrame,
        full_input_state: tuple[int],
        marginal_distribution: pd.Series,
        input_subset=None,
    ) -> "TriggeringCoefficientMax":
        marginal_pr = compute_marginal_pr(
            target_subset=subset,
            target_subset_state=subset_state,
            marginal_distribution=marginal_distribution,
        )
        # Find maximal TC over subsets of the input
        input_subsets = pyphi.utils.powerset(triggered_tpm.index.names, nonempty=True)
        return max(
            cls(
                subset=subset,
                subset_state=subset_state,
                triggered_tpm=triggered_tpm,
                full_input_state=full_input_state,
                marginal_pr=marginal_pr,
                input_subset=input_subset,
            )
            for input_subset in input_subsets
        )


@dataclass
class TriggeringCoefficientRelation:
    value: float


def compute_triggering_coefficients(
    distinctions,
    input_state,
    triggered_tpm,
    marginal_distribution,
) -> dict[tuple[int], TriggeringCoefficient]:
    return {
        distinction.mechanism: TriggeringCoefficient(
            subset=distinction.node_labels.coerce_to_labels(distinction.mechanism),
            subset_state=distinction.mechanism_state,
            triggered_tpm=triggered_tpm,
            full_input_state=input_state,
            marginal_distribution=marginal_distribution,
        )
        for distinction in distinctions
    }


def compute_backward_conditional_pr(
    system_subset: tuple[str],
    system_subset_state: tuple[int],
    tpm: pd.DataFrame,
    input_state: tuple[int],
    forward_conditional_pr: Optional[float] = None,
) -> float:
    """Compute probability of an input state given a system subset state: Pr(w | m)."""
    if not set(system_subset).issubset(tpm.columns.names):
        raise ValueError(f"subset must be in the TPM column names; got {system_subset}")
    if forward_conditional_pr is None:
        forward_conditional_pr = compute_conditional_pr(
            system_subset=system_subset,
            system_subset_state=system_subset_state,
            tpm=tpm,
            input_state=input_state,
        )
    normalization = utils.dataframe.normalize_value(
        marginalize(tpm, system_subset, axis="columns")
        .loc[:, system_subset_state]
        .sum()
    )
    return forward_conditional_pr / normalization


def compute_conditional_pr(
    system_subset: tuple[str],
    system_subset_state: tuple[int],
    tpm: pd.DataFrame,
    input_state: tuple[int],
) -> float:
    """Compute probability of a system subset state given an input state: Pr(m | w)."""
    if not set(system_subset).issubset(tpm.columns.names):
        raise ValueError(f"subset must be in the TPM column names; got {system_subset}")
    # Condition on the input state
    effect_repertoire = tpm.loc[input_state]
    # Marginalize out non-subset nodes at t+tau
    effect_repertoire = marginalize(effect_repertoire, system_subset, axis="columns")
    # Get the probability for the actual subset state
    return effect_repertoire.loc[system_subset_state]


def compute_marginal_pr(
    target_subset: tuple[str],
    target_subset_state: tuple[int],
    marginal_distribution: pd.Series,
) -> float:
    """Compute marginal probability of a target subset state: Pr(m)."""
    if not set(target_subset).issubset(marginal_distribution.index.names):
        raise ValueError(
            f"subset must be in the marginal distribution index; got {target_subset}"
        )
    marginal_distribution = marginalize(
        marginal_distribution, target_subset, axis="columns"
    )
    return marginal_distribution.loc[target_subset_state]


def marginalize(
    tpm: ArrayLike,
    subset: Iterable[int | str],
    axis: int = None,
    groupby_axis: int = None,
) -> ArrayLike | pd.Series:
    """Marginalize over nodes OUTSIDE the given subset.

    Normalization is done across ``axis``.
    """
    if isinstance(tpm, pd.Series):
        result = tpm.groupby(list(subset)).sum()
        return result / result.sum()
    elif axis is None:
        raise ValueError("if axis must be provided with a DataFrame")
    if not subset:
        # Marginalize over all nodes; i.e., take the mean
        return tpm.mean(axis=axis)
    else:
        return _marginalize_groupby(
            sbs_tpm=tpm, subset=subset, axis=axis, groupby_axis=groupby_axis
        )


def _marginalize_groupby(
    sbs_tpm: ArrayLike,
    subset: Iterable[str],
    axis: int | str,
    groupby_axis: int | str = None,
) -> ArrayLike:
    """Marginalize implemented as a groupby on a dataframe."""
    if groupby_axis is None:
        groupby_axis = _infer_axis(df=sbs_tpm, subset=subset)
    result = sbs_tpm.groupby(list(subset), axis=groupby_axis).sum()
    div_axis = {
        "rows": "columns",
        "columns": "rows",
        0: 1,
        1: 0,
    }[axis]
    return result.divide(result.sum(axis=axis), axis=div_axis)


def _infer_axis(df: pd.DataFrame, subset: Iterable[str]) -> str:
    """Return whether subset refers to index or columns."""
    if set(subset).issubset(df.index.names):
        return "rows"
    elif set(subset).issubset(df.columns.names):
        return "columns"
    raise ValueError(f"{subset} is not a subset of index or column names")


def sequentially_triggered_state(
    input_state: tuple[int], tpm: ExplicitTPM, node_sets: Iterable[Iterable[int]]
) -> tuple[int]:
    """Find the system state triggered by the input by iteratively conditioning
    and taking the most probable state of each set of nodes.
    """
    state = conditioning_state = list(input_state)
    node_sets = list(map(set, node_sets))
    all_indices = set.union(*node_sets)
    for conditioning_indices, system_indices in sliding_window(2, node_sets):
        other_indices = all_indices - conditioning_indices - system_indices
        tpm = tpm.condition_tpm(dict(zip(conditioning_indices, conditioning_state)))
        conditioning_state = most_probable_state(tpm, system_indices, other_indices)
        state.extend(conditioning_state)
    return tuple(state)


def most_probable_state(
    tpm: ArrayLike, system_indices: tuple[int], other_indices: tuple[int]
) -> tuple[int]:
    """Return the most probable state of the system indices, ignoring the other
    indices.
    """
    # Get a TPM over the system indices
    tpm = tpm.marginalize_out(other_indices)[..., list(system_indices)]
    tpm = pyphi.convert.sbn2sbs(tpm)
    # Marginalize over previous states to get distribution over next states
    distribution = tpm.mean(axis=0)
    # Find the most probable state
    next_states = list(pyphi.utils.all_states(int(np.log2(len(distribution)))))
    return next_states[np.argmax(distribution)]
