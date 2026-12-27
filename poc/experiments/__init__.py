"""Registered experiments for this proof of concept. To add one, write a class and list it here."""

from .base import Experiment
from .benchmark import Benchmark
from .cold_start import ColdStart
from .qassmax import AttentionScaling
from .robustness import Robustness
from .scaling import Scaling
from .shift import Shift

ALL_EXPERIMENTS: tuple[type[Experiment], ...] = (
    AttentionScaling,
    ColdStart,
    Benchmark,
    Scaling,
    Shift,
    Robustness,
)

__all__ = ["ALL_EXPERIMENTS", "Experiment"]
