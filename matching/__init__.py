# __init__.py

"""Package for computing matching values."""

import pickle
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd
import pyphi
from numpy.typing import ArrayLike
from pyphi.new_big_phi import PhiStructure

from . import utils
from .perception import PerceptualAnalysis, PerceptualStructures


class MatchingAnalysis:
    """Class for computing matching quantities for a system.

    Arguments:
        triggered_tpm (pd.DataFrame | ArrayLike): The TPM used to compute
            triggering coefficients. Rows correspond to input states, columns
            correspond to system states. Entry (i, j) gives the probability that
            input state i triggers system state j.
        phi_structures (Mapping[tuple[int], PhiStructure]): Mapping from
            substrate states to PhiStructures.

    Keyword Arguments:
        name (str | None): Name of the system.
        world_distribution (pd.Series | None): Default distribution of input
            states to use when computing matching.
        parallel_kwargs (dict | None): Keyword arguments to pass to
            parallelization functions. See the `utils.parallel` module.
    """

    def __init__(
        self,
        triggered_tpm: pd.DataFrame | ArrayLike,
        node_indices: tuple[int],
        system_indices: tuple[int],
        node_labels: pyphi.labels.NodeLabels,
        phi_structures: Mapping[tuple[int], PhiStructure],
        perceptual_analyses: Optional[dict] = None,
        world_distribution: Optional[pd.Series] = None,
        input_states: Optional[Iterable[tuple[int]]] = None,
        name: Optional[str] = None,
        parallel_kwargs: Optional[dict] = None,
    ):
        self.name = name
        self.tpm = triggered_tpm
        self.phi_structures = phi_structures

        self.node_indices = node_indices
        self.system_indices = system_indices
        self.node_labels = node_labels
        self.system_labels = self.node_labels.coerce_to_labels(self.system_indices)
        # Input indices are the complement of the system indices
        self.input_indices = tuple(
            sorted(set(self.node_indices) - set(self.system_indices))
        )
        self.input_labels = self.node_labels.coerce_to_indices(self.input_indices)

        if input_states is None:
            input_states = pyphi.utils.all_states(len(self.input_indices))
        self.input_states = tuple(input_states)

        self.world_distribution = world_distribution
        self.parallel_kwargs = parallel_kwargs or dict()

        self._perceptual_analysis_cache = perceptual_analyses or dict()

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(name={self.name!r}, "
            f"system_indices={self.system_indices!r})"
        )

    def __str__(self):
        return self.__repr__()

    def __len__(self):
        return len(self.system_indices)

    def __eq__(self, other):
        return self.tpm == other.tpm and self.system_indices == other.system_indices

    @cached_property
    def triggered_tpm(self) -> pd.DataFrame:
        """The TPM used to compute triggering coefficients."""
        if isinstance(self.tpm, pd.DataFrame):
            return self.tpm
        return triggered_tpm_to_dataframe(
            tpm=self.tpm,
            input_indices=self.input_indices,
            system_indices=self.system_indices,
            node_labels=self.node_labels,
        )

    def matching(
        self,
        world_sample: Iterable[tuple[int]] = None,
        noise_sample: Iterable[tuple[int]] = None,
        world_distribution: pd.Series = None,
        noise_distribution: pd.Series = None,
        size: int = None,
    ) -> "MatchingResult":
        """Return the matching coefficient between the given world & noise samples."""
        if world_distribution is None:
            world_distribution = self.world_distribution
        if noise_distribution is None:
            noise_distribution = self.noise_distribution
        if world_sample is None:
            world_sample = self.sample(world_distribution, size=size)
        if noise_sample is None:
            noise_sample = self.sample(noise_distribution, size=size)
        if len(world_sample) != len(noise_sample):
            raise ValueError(
                "samples must be the same size; got world sample of "
                f"{len(world_sample)} and noise sample of {len(noise_sample)}"
            )
        world_structures = self.perceptual_structures(world_sample)
        world_perceptual_projection = self.perceptual_projection(world_sample)
        noise_structures = self.perceptual_structures(noise_sample)
        noise_perceptual_projection = self.perceptual_projection(noise_sample)
        value = world_structures.perception - noise_structures.perception
        return MatchingResult(
            value=value,
            world_sample=world_sample,
            sample_size=len(world_sample),
            world_perception=world_structures.perception,
            world_differentiation=world_structures.differentiation,
            world_distribution=world_distribution,
            world_structures=world_structures,
            world_perceptual_projection=world_perceptual_projection,
            noise_sample=noise_sample,
            noise_perception=noise_structures.perception,
            noise_differentiation=noise_structures.differentiation,
            noise_distribution=noise_distribution,
            noise_structures=noise_structures,
            noise_perceptual_projection=noise_perceptual_projection,
        )

    def perception(self, states: Iterable[tuple[int]]) -> float:
        """The perception for the given input states."""
        return self.perceptual_structures(states).perception

    def differentiation(self, states: Iterable[tuple[int]]) -> float:
        """The differentiation for the given states."""
        return self.perceptual_structures(states).differentiation

    def perceptual_projection(self, states: Iterable[tuple[int]]) -> float:
        """The perceptual projection (or perceptual differentiation structure) for the given states."""
        return self.perceptual_structures(states).perceptual_projection

    def perceptual_structures(
        self, states: Iterable[tuple[int]]
    ) -> PerceptualStructures:
        # NOTE: Sequence information (ordering & presence of duplicates) is lost
        # here, since `perceptual_analyses()` returns a mapping from (unique)
        # states to PerceptualAnalysis. The duplicates can be omitted and we can
        # ignore the ordering since we'll be taking a projection.
        return PerceptualStructures(self.perceptual_analyses(states).values())

    def perceptual_analyses(self, states) -> dict[tuple[int], PerceptualAnalysis]:
        """Mapping from a substrate state to the corresponding PerceptualAnalysis object."""
        states = set(states)
        missing_states = states - set(self._perceptual_analysis_cache)
        available_states = states - missing_states
        available_results = {
            state: self.perceptual_analysis(state) for state in available_states
        }
        if missing_states:
            new_results = self._perceptual_analyses(missing_states)
        else:
            new_results = dict()
        return {**available_results, **new_results}

    def _perceptual_analyses(self, states) -> dict[tuple[int], PerceptualAnalysis]:
        kwargs = [
            dict(
                input_state=self.input_state(state),
                phi_structure=self.phi_structures[state],
                triggered_tpm=self.triggered_tpm,
                marginal_distribution=self.marginal_distribution,
                progress=self.parallel_kwargs.get("progress"),
            )
            for state in states
        ]
        results = utils.parallel.doublestarmap(
            PerceptualAnalysis,
            kwargs,
            **self.parallel_kwargs,
        )
        results = dict(zip(states, results))
        self._perceptual_analysis_cache.update(results)
        return results

    def perceptual_analysis(self, state):
        """Return the PerceptualAnalysis for the given substrate state."""
        if state not in self._perceptual_analysis_cache:
            result = PerceptualAnalysis(
                input_state=self.input_state(state),
                phi_structure=self.phi_structures[state],
                triggered_tpm=self.triggered_tpm,
                marginal_distribution=self.marginal_distribution,
                progress=self.parallel_kwargs.get("progress"),
            )
            self._perceptual_analysis_cache[state] = result
        return self._perceptual_analysis_cache[state]

    def input_state(self, state):
        """Return the state of the input elements given a full state tuple."""
        return tuple(state[i] for i in self.input_indices)

    @cached_property
    def marginal_distribution(self):
        """The marginal distribution used in evaluating the triggering
        coefficient.
        """
        return marginal_distribution(self.triggered_tpm)

    @cached_property
    def noise_distribution(self):
        """Return the uniform distribution over the input states, corresponding
        a structureless world.
        """
        return pd.Series(
            index=sorted(self.input_states), data=1 / len(self.input_states)
        )

    def world_sample(self, size: int = 1):
        """Sample from the world distribution."""
        return self.sample(self.world_distribution, size=size)

    def noise_sample(self, size: int = 1):
        """Sample from the noise distribution."""
        return self.sample(self.noise_distribution, size=size)

    @staticmethod
    def sample(distribution: pd.Series, size: int = 1) -> pd.Series:
        """Generate a sample from the given distribution.

        Assumes the index contains the possible values, and the values contain the
        probabilities.
        """
        return np.random.choice(distribution.index, p=distribution.values, size=size)

    def to_pickle(self, path):
        """Write the Matching object to a pickle file."""
        path = Path(path)
        with path.open("wb") as f:
            pickle.dump(self, f)
        return path


def marginal_distribution(triggered_tpm):
    # Average over all input states
    return triggered_tpm.mean(axis="rows")


def triggered_tpm_to_dataframe(
    tpm: ArrayLike,
    input_indices: tuple[int],
    system_indices: tuple[int],
    node_labels: pyphi.labels.NodeLabels,
) -> pd.DataFrame:
    """Convert a TPM to a DataFrame with MultiIndex."""
    # Create DataFrame from TPM
    input_states = pyphi.utils.all_states(len(input_indices))
    row_names = node_labels.coerce_to_labels(input_indices)
    index = pd.MultiIndex.from_tuples(input_states, names=row_names)
    system_states = pyphi.utils.all_states(len(system_indices))
    col_names = node_labels.coerce_to_labels(system_indices)
    columns = pd.MultiIndex.from_tuples(system_states, names=col_names).reorder_levels(
        col_names
    )
    return pd.DataFrame(
        data=tpm,
        index=index,
        columns=columns,
    )


@dataclass
class MatchingResult:
    value: float
    sample_size: int
    world_sample: tuple[tuple[int]]
    world_perception: float
    world_differentiation: float
    world_distribution: pd.Series
    world_structures: PerceptualStructures
    world_perceptual_projection: PerceptualStructures
    noise_sample: tuple[tuple[int]]
    noise_perception: float
    noise_distribution: pd.Series
    noise_differentiation: float
    noise_structures: PerceptualStructures
    noise_perceptual_projection: PerceptualStructures

    def to_dict(self, include_structures=False):
        dct = {
            "value": self.value,
            "sample_size": self.sample_size,
            "world_sample": self.world_sample,
            "world_perception": self.world_perception,
            "world_differentiation": self.world_differentiation,
            "world_distribution": self.world_distribution,
            "noise_sample": self.noise_sample,
            "noise_perception": self.noise_perception,
            "noise_differentiation": self.noise_differentiation,
            "noise_distribution": self.noise_distribution,
        }
        if include_structures:
            dct.update(
                {
                    "world_structures": self.world_structures,
                    "world_perceptual_projection": self.world_perceptual_projection,
                    "noise_structures": self.noise_structures,
                    "noise_perceptual_projection": self.noise_perceptual_projection,
                }
            )
        return dct

    def to_pandas(self, include_structures=False):
        return pd.Series(self.to_dict(include_structures=include_structures))
