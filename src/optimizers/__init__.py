"""Optimizer implementations for metric prompt optimization."""

from src.optimizers.base import Optimizer
from src.optimizers.genetic import GeneticOptimizer

__all__ = ["Optimizer", "GeneticOptimizer"]

# DSPy optimizer is optional — only available when dspy-ai is installed
try:
    from src.optimizers.dspy_optimizer import DSPyOptimizer

    __all__.append("DSPyOptimizer")
except ImportError:
    pass
