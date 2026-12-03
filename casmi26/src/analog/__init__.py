"""Bounded, mass-checked analog propagation without external compound data."""
from .transformations import TransformationSpec, transformation_specs
from .analog_propagation import (
    analog_parent_mass_windows, enumerate_analog_candidates,
    natural_product_heuristic_score, propagate_analog_candidates,
    shifted_cosine_similarity,
)

__all__ = ["TransformationSpec", "transformation_specs", "analog_parent_mass_windows",
           "enumerate_analog_candidates", "natural_product_heuristic_score",
           "propagate_analog_candidates", "shifted_cosine_similarity"]
