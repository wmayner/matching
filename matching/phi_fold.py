# phi_fold.py

"""Functions for constructing slices of phi-structures."""

from functools import cached_property
from typing import Iterable

from tqdm.auto import tqdm
from pyphi.models.mechanism import Concept
from pyphi.models.subsystem import CauseEffectStructure
from pyphi.new_big_phi import PhiStructure
from pyphi.relations import AnalyticalRelations, ConcreteRelations

from .triggering import TriggeringCoefficient

PROGRESS_THRESHOLD = 1000


class PhiFold(PhiStructure):
    RELATION_CLASS = ConcreteRelations

    def __init__(self, *args, progress=True, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.relations, AnalyticalRelations):
            raise ValueError(
                "cannot create PhiFold with AnalyticalRelations; try computing "
                'relations with RELATION_COMPUTATION = "CONCRETE"'
            )
        relations = self.relations
        if len(self.relations) >= PROGRESS_THRESHOLD and progress:
            relations = tqdm(self.relations, desc="Filtering relations")
        # Filter relations
        self._relations = self.RELATION_CLASS(
            [r for r in relations if any(d in r for d in self.distinctions)]
        )

    @classmethod
    def from_distinctions(
        cls,
        distinctions: Iterable[Concept],
        phi_structure: PhiStructure,
        **kwargs,
    ):
        return cls(
            sia=phi_structure.sia,
            distinctions=CauseEffectStructure(distinctions),
            relations=phi_structure.relations,
            **kwargs,
        )


class DistinctionFoldRelations(ConcreteRelations):
    def _sum_phi(self):
        return sum(relation.phi / len(relation) for relation in self)


class DistinctionFold(PhiFold):
    RELATION_CLASS = DistinctionFoldRelations


class TriggeredDistinctionFold(DistinctionFold):
    """The triggered component of a distinction fold. The big phi value is
    weighted by the triggering coefficient.
    """

    def __init__(
        self, triggering_coefficient: TriggeringCoefficient, *args, **kwargs
    ) -> None:
        self.triggering_coefficient = triggering_coefficient
        super().__init__(*args, **kwargs)

    def _repr_columns(self):
        return [
            ("Perception", self.perception),
            ("Triggering coefficient", self.triggering_coefficient.value),
        ] + super()._repr_columns()

    @cached_property
    def perception(self) -> float:
        """The perception value of the distinction fold."""
        return self.triggering_coefficient.value * self.big_phi

    @classmethod
    def from_distinction_fold(
        cls,
        triggering_coefficient: TriggeringCoefficient,
        distinction_fold: DistinctionFold,
        **kwargs,
    ) -> TriggeringCoefficient:
        return cls(
            triggering_coefficient,
            distinction_fold.sia,
            distinction_fold.distinctions,
            distinction_fold.relations,
            **kwargs,
        )


def triggered_distinction_fold(phi_structure, distinction, progress=False):
    """Return the triggered distinction fold of the given distinction."""
    distinction_fold = DistinctionFold.from_distinctions(
        [distinction],
        phi_structure,
        progress=progress,
    )
    return TriggeredDistinctionFold.from_distinction_fold(
        distinction.triggering_coefficient,
        distinction_fold,
        progress=progress,
    )
