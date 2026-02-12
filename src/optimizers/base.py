"""Abstract base class for prompt optimizers.

All optimizers accept an annotated dataset, a loss function, and configuration,
then return a dictionary mapping prompt names to optimized instruction strings.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from src.data.annotations import SingleMetricAnnotation
from src.losses.functions import Loss

logger = logging.getLogger(__name__)


class Optimizer(ABC):
    """Abstract base class for prompt optimization algorithms.

    Subclasses implement the `optimize` method which searches for improved
    prompt instructions given annotated training data and a loss function.
    """

    @abstractmethod
    def optimize(
        self,
        dataset: SingleMetricAnnotation,
        loss: Loss,
        config: Dict[str, Any],
        llm_caller: Optional[Any] = None,
    ) -> Dict[str, str]:
        """Run the optimization loop and return optimized prompts.

        Args:
            dataset: Annotated evaluation samples with ground truth scores.
            loss: Loss function measuring prediction vs. ground truth alignment.
            config: Optimizer-specific hyperparameters.
            llm_caller: Optional callable for LLM interactions. Should accept
                a prompt string and return a string response. Required by
                optimizers that use LLM-based mutations.

        Returns:
            Dictionary mapping prompt names to optimized instruction strings.
        """
        ...
