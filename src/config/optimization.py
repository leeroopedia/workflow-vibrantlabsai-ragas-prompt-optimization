"""Configuration dataclasses for instruction and demonstration optimization.

These configuration objects control how the optimization process is parameterized
and are passed to the metric's train() or optimizer's optimize() method.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional

from src.losses.functions import Loss


@dataclass
class DemonstrationConfig:
    """Configuration for few-shot demonstration optimization.

    Controls how annotated examples are selected and embedded as few-shot
    demonstrations in metric prompts.

    Attributes:
        enabled: Whether demonstration optimization is active.
        top_k: Number of most similar examples to include as demonstrations.
        threshold: Minimum similarity score for including an example.
        technique: Example selection strategy — 'random' picks randomly,
            'similarity' picks the most similar examples to the current input.
    """

    enabled: bool = True
    top_k: int = 3
    threshold: float = 0.7
    technique: Literal["random", "similarity"] = "similarity"


@dataclass
class InstructionConfig:
    """Configuration for instruction (prompt text) optimization.

    Controls which optimizer to use, the loss function, and optimizer-specific
    hyperparameters.

    Attributes:
        enabled: Whether instruction optimization is active.
        optimizer_type: Which optimizer backend to use.
        loss: Loss function for measuring optimization progress.
            If None, an appropriate loss is auto-selected based on metric type.
        optimizer_config: Hyperparameters passed to the selected optimizer.
            For GeneticOptimizer: population_size, num_generations,
                num_demonstrations, sample_size, mutation_rate.
            For DSPyOptimizer: num_candidates, max_bootstrapped_demos,
                max_labeled_demos, init_temperature, auto, seed.
    """

    enabled: bool = True
    optimizer_type: Literal["genetic", "dspy"] = "genetic"
    loss: Optional[Loss] = None
    optimizer_config: Dict[str, Any] = field(default_factory=lambda: {
        "population_size": 3,
        "num_generations": 3,
        "sample_size": 12,
    })
