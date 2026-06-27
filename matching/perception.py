# perception.py

"""Functions to compute perceptual structures & perception values."""

from functools import cached_property
from typing import Iterable, Mapping, Optional

from tqdm.auto import tqdm

import numpy as np
import pandas as pd
from pyphi.models.mechanism import Concept
from pyphi.models.subsystem import CauseEffectStructure
from pyphi.new_big_phi import PhiStructure
from pyphi.relations import ConcreteRelations, Relation

from .triggering import (
    TriggeringCoefficient,
    TriggeringCoefficientRelation,
    compute_triggering_coefficients,
)
from .utils.common import optional_tqdm


class MaxUnionMixin:
    """Mixin for unioning collections of objects while maximizing a particular
    attribute in case of duplicates."""

    @classmethod
    def union(
        cls,
        *args,
        maximize: Optional[str] = None,
        progress: bool = False,
        desc: str = "",
        **kwargs
    ):
        """Return the union of the arguments, maximizing the given attribute.

        Keyword arguments are passed on to the class constructor.
        """
        if maximize is None:
            raise ValueError("Must specify attribute to maximize in case of duplicates")
        _union = dict()
        for collection in tqdm(args, desc=desc, disable=not progress):
            for object in collection:
                if object in _union:
                    existing = _union[object]
                    if getattr(object, maximize) > getattr(existing, maximize):
                        # IMPORTANT: need to explicitly remove the object since
                        # dict implementation does handle hash collisions
                        del _union[object]
                        _union[object] = object
                else:
                    _union[object] = object
        return cls(_union, **kwargs)


class SetTriggeringCoefficientsMixin:
    def set_triggering_coefficients(
        self, triggering_coefficients: Mapping[tuple[int], TriggeringCoefficient]
    ):
        for object in self:
            object.set_triggering_coefficients(triggering_coefficients)
        return self


class PerceptualDistinction(Concept):
    """A distinction equipped with a perception value."""

    @cached_property
    def perception(self) -> float:
        return self.triggering_coefficient.value * self.phi

    def set_triggering_coefficients(
        self, triggering_coefficients: Mapping[tuple[int], TriggeringCoefficient]
    ):
        self.triggering_coefficient = triggering_coefficients[self.mechanism]
        return self

    def eq_attrs(self) -> tuple:
        return (
            self.mechanism,
            self.mechanism_state,
            self.cause.purview,
            self.cause.specified_state.state,
            self.effect.purview,
            self.effect.specified_state.state,
        )

    def __eq__(self, other) -> bool:
        return self.eq_attrs() == other.eq_attrs()

    def __hash__(self) -> int:
        return hash(self.eq_attrs())

    @classmethod
    def from_distinction(cls, distinction: Concept):
        return cls(
            mechanism=distinction.mechanism,
            cause=distinction.cause,
            effect=distinction.effect,
        )


class PerceptualDistinctions(
    MaxUnionMixin, SetTriggeringCoefficientsMixin, CauseEffectStructure
):
    """A collection of distinctions equipped with a perception value."""

    @cached_property
    def perception(self) -> float:
        return sum(distinction.perception for distinction in self)

    @classmethod
    def from_distinctions(
        cls,
        distinctions: Iterable[Concept],
    ):
        resolved_congruence = None
        if isinstance(distinctions, CauseEffectStructure):
            resolved_congruence = distinctions.resolved_congruence
        distinctions = (
            PerceptualDistinction.from_distinction(
                distinction,
            )
            for distinction in distinctions
        )
        return cls(
            concepts=distinctions,
            resolved_congruence=resolved_congruence,
        )

    def resolve_conflicts(self, maximize: str):
        """Remove duplicate distinctions, maximizing the given attribute."""
        return self.union(
            self, maximize=maximize, resolved_congruence=self.resolved_congruence
        )

    def to_pandas(self):
        df = super().to_pandas()
        perception_data = pd.DataFrame(
            [
                {
                    "mechanism": distinction.mechanism,
                    "perception": distinction.perception,
                    "triggering_coefficient": distinction.triggering_coefficient.value,
                    "connectedness": distinction.triggering_coefficient.connectedness,
                }
                for distinction in self
            ]
        )
        df = pd.merge(df, perception_data, on="mechanism")
        return df


class PerceptualRelation(SetTriggeringCoefficientsMixin, Relation):
    """A relation equipped with a perception value."""

    @cached_property
    def perception(self) -> float:
        return self.phi * self.triggering_coefficient.value

    @cached_property
    def triggering_coefficient(self) -> TriggeringCoefficientRelation:
        return TriggeringCoefficientRelation(
            sum(distinction.triggering_coefficient.value for distinction in self)
            / len(self)
        )

    @cached_property
    def faces(self):
        faces = super().faces
        for face in faces:
            face.perception = self.perception
        return faces

    @classmethod
    def from_relation(
        cls,
        relation: Relation,
    ):
        return cls(PerceptualDistinctions.from_distinctions(relation))


class PerceptualRelations(
    MaxUnionMixin, SetTriggeringCoefficientsMixin, ConcreteRelations
):
    """A collection of relations equipped with perception values."""

    @cached_property
    def perception(self) -> float:
        return sum(relation.perception for relation in self)

    @classmethod
    def from_relations(
        cls,
        relations: ConcreteRelations,
    ):
        return cls(
            (PerceptualRelation.from_relation(relation) for relation in relations)
        )


class PerceptualStructure(PhiStructure):
    def __init__(self, *args, **kwargs):
        self._triggering_coefficients_set = False
        super().__init__(*args, **kwargs)

    @classmethod
    def from_phi_structure(
        cls,
        phi_structure: PhiStructure,
    ):
        distinctions = PerceptualDistinctions.from_distinctions(
            phi_structure.distinctions
        )
        relations = PerceptualRelations.from_relations(phi_structure.relations)
        return cls(
            phi_structure.sia,
            distinctions,
            relations,
        )

    @cached_property
    def perception(self) -> float:
        return self.distinctions.perception + self.relations.perception

    def set_triggering_coefficients(
        self, triggering_coefficients: Mapping[tuple[int], TriggeringCoefficient]
    ):
        self.distinctions.set_triggering_coefficients(triggering_coefficients)
        self.relations.set_triggering_coefficients(triggering_coefficients)
        self._triggering_coefficients_set = True
        return self

    def _repr_columns(self) -> list:
        cols = [
            "Perception",
            "Perception_d",
            "Perception_r",
        ]
        if self._triggering_coefficients_set:
            values = [
                self.perception,
                self.distinctions.perception,
                self.relations.perception,
            ]
        else:
            values = [np.nan] * 3
        return list(zip(cols, values)) + super()._repr_columns()


class PerceptualAnalysis:
    """Handles the computation and assignment of triggering coefficients."""

    def __init__(
        self,
        input_state: tuple[int],
        phi_structure: PhiStructure,
        triggered_tpm: pd.DataFrame,
        marginal_distribution: pd.Series,
        progress=None,
    ) -> None:
        self.input_state = input_state
        self.perceptual_structure = PerceptualStructure.from_phi_structure(
            phi_structure
        )
        self.triggered_tpm = triggered_tpm
        self.marginal_distribution = marginal_distribution
        self.progress = progress
        # Compute and assign triggering coefficients to components
        self.perceptual_structure.set_triggering_coefficients(
            self.triggering_coefficients
        )

    @cached_property
    def triggering_coefficients(self) -> dict[tuple[int], TriggeringCoefficient]:
        """Mapping from mechanisms to triggering coefficients."""
        return compute_triggering_coefficients(
            optional_tqdm(
                self.distinctions,
                progress=self.progress,
                desc="Triggering coefficients",
            ),
            input_state=self.input_state,
            triggered_tpm=self.triggered_tpm,
            marginal_distribution=self.marginal_distribution,
        )

    _INHERITED_ATTRS = {
        "sia",
        "distinctions",
        "relations",
        "perception",
    }

    def __getattr__(self, attr):
        if attr in self._INHERITED_ATTRS:
            return getattr(self.perceptual_structure, attr)
        return super().__getattribute__(attr)


class PerceptualStructures:
    """A collection of perceptual structures."""

    def __init__(self, structures: Iterable[PerceptualStructure]):
        self.structures = tuple(structures)

    @property
    def differentiation(self) -> float:
        """Return the sum of φ of the projection."""
        return self.differentiation_projection.big_phi

    @cached_property
    def differentiation_projection(self) -> PerceptualStructure:
        """Project the structures to a flat representation of unique components,
        maximizing phi.
        """
        return self.project(maximize="phi")

    @property
    def perception(self) -> float:
        """The sum of perception of the projection."""
        return self.perceptual_projection.perception

    @cached_property
    def perceptual_projection(self) -> PerceptualStructure:
        """The unique components across all structures, with perception
        maximized in case of duplicates.
        """
        return self.project(maximize="perception")

    def project(
        self, maximize: Optional[str] = None, progress: bool = False
    ) -> PerceptualStructure:
        # TODO sia union?
        sia = self.structures[0].sia
        distinctions = PerceptualDistinctions.union(
            *(structure.distinctions for structure in self.structures),
            maximize=maximize,
            progress=progress,
            desc="Structures [distinctions]",
        )
        relations = PerceptualRelations.union(
            *(structure.relations for structure in self.structures),
            maximize=maximize,
            progress=progress,
            desc="Structures [relations]",
        )
        instance = PerceptualStructure(sia, distinctions, relations)
        # Triggering coefficients have already been set during initialization
        instance._triggering_coefficients_set = True
        return instance
