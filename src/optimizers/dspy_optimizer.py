"""DSPy-based optimizer using MIPROv2 for prompt optimization.

Leverages DSPy's MIPROv2 teleprompter to jointly optimize both prompt
instructions and few-shot demonstrations. Requires the ``dspy-ai`` package.

This mirrors the Ragas DSPyOptimizer implementation.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from src.data.annotations import SingleMetricAnnotation
from src.losses.functions import Loss
from src.optimizers.base import Optimizer

logger = logging.getLogger(__name__)


@dataclass
class DSPyOptimizer(Optimizer):
    """Optimize metric prompts using DSPy's MIPROv2 algorithm.

    MIPROv2 searches over instruction-demonstration combinations to find
    the prompt configuration that minimizes the loss on annotated data.
    This is more thorough than genetic optimization but requires more
    data and compute.

    Attributes:
        num_candidates: Number of prompt instruction variants to explore.
        max_bootstrapped_demos: Maximum auto-generated few-shot demonstrations.
        max_labeled_demos: Maximum human-labeled demonstrations to include.
        init_temperature: Exploration temperature for candidate generation.
        auto: Optimization thoroughness — 'light', 'medium', or 'heavy'.
        seed: Random seed for reproducibility.
        verbose: Whether to print DSPy's internal logs.
        cache_dir: Optional directory for caching optimization results.

    Example:
        >>> optimizer = DSPyOptimizer(num_candidates=10, auto="light")
        >>> optimized = optimizer.optimize(
        ...     dataset=annotations,
        ...     loss=MSELoss(),
        ...     config={},
        ...     llm_caller=my_llm_function,
        ... )
    """

    num_candidates: int = 10
    max_bootstrapped_demos: int = 5
    max_labeled_demos: int = 5
    init_temperature: float = 1.0
    auto: Literal["light", "medium", "heavy"] = "light"
    seed: int = 9
    verbose: bool = False
    cache_dir: Optional[str] = None

    def optimize(
        self,
        dataset: SingleMetricAnnotation,
        loss: Loss,
        config: Dict[str, Any],
        llm_caller: Optional[Callable] = None,
    ) -> Dict[str, str]:
        """Run DSPy MIPROv2 optimization.

        Args:
            dataset: Annotated samples (50+ recommended for best results).
            loss: Loss function for measuring optimization progress.
            config: Additional configuration overrides. Supported keys:
                - num_candidates, max_bootstrapped_demos, max_labeled_demos,
                  init_temperature, auto, seed, verbose.
            llm_caller: Function for LLM interactions. Used to configure
                the DSPy language model backend.

        Returns:
            Dictionary mapping prompt names to optimized instruction strings.

        Raises:
            ImportError: If dspy-ai is not installed.
            ValueError: If the dataset is too small.
        """
        try:
            import dspy
        except ImportError:
            raise ImportError(
                "DSPy optimizer requires the 'dspy-ai' package. "
                "Install it with: pip install dspy-ai"
            )

        # Apply config overrides
        num_candidates = config.get("num_candidates", self.num_candidates)
        max_bootstrapped = config.get("max_bootstrapped_demos", self.max_bootstrapped_demos)
        max_labeled = config.get("max_labeled_demos", self.max_labeled_demos)
        temperature = config.get("init_temperature", self.init_temperature)
        auto = config.get("auto", self.auto)
        seed = config.get("seed", self.seed)
        verbose = config.get("verbose", self.verbose)

        if len(dataset) < 5:
            raise ValueError(
                f"DSPyOptimizer requires at least 5 annotated samples, "
                f"got {len(dataset)}. 50+ samples recommended for best results."
            )

        # Check cache
        cache_key = self._generate_cache_key(dataset, loss, config)
        cached = self._load_from_cache(cache_key)
        if cached is not None:
            logger.info("Loaded optimized prompts from cache.")
            return cached

        logger.info(
            "Starting DSPy MIPROv2 optimization: num_candidates=%d, auto=%s",
            num_candidates, auto,
        )

        # Discover prompt names
        prompt_names = self._get_prompt_names(dataset)
        if not prompt_names:
            logger.warning("No prompt annotations found. Returning empty result.")
            return {}

        optimized_prompts: Dict[str, str] = {}

        for prompt_name in prompt_names:
            logger.info("Optimizing prompt: %s", prompt_name)

            # Convert dataset to DSPy examples
            trainset = self._to_dspy_examples(dataset, prompt_name, dspy)

            if not trainset:
                logger.warning("No examples found for prompt '%s'. Skipping.", prompt_name)
                continue

            # Build DSPy signature from prompt annotations
            signature = self._build_signature(dataset, prompt_name, dspy)

            # Create DSPy module
            module = dspy.Predict(signature)

            # Build metric function
            metric_fn = self._create_dspy_metric(loss, dataset.name)

            # Configure and run MIPROv2
            teleprompter = dspy.MIPROv2(
                metric=metric_fn,
                auto=auto,
                num_candidates=num_candidates,
                init_temperature=temperature,
                verbose=verbose,
                seed=seed,
            )

            try:
                optimized_module = teleprompter.compile(
                    module,
                    trainset=trainset,
                    max_bootstrapped_demos=max_bootstrapped,
                    max_labeled_demos=max_labeled,
                )
                instruction = self._extract_instruction(optimized_module, dspy)
                optimized_prompts[prompt_name] = instruction
                logger.info("  Optimized instruction for '%s' (%d chars)", prompt_name, len(instruction))
            except Exception as e:
                logger.error("  DSPy optimization failed for '%s': %s", prompt_name, e)
                optimized_prompts[prompt_name] = self._get_default_instruction(dataset, prompt_name)

        # Cache results
        self._save_to_cache(cache_key, optimized_prompts)

        logger.info("DSPy optimization complete.")
        return optimized_prompts

    def _get_prompt_names(self, dataset: SingleMetricAnnotation) -> List[str]:
        """Extract unique prompt names from annotations."""
        names: set = set()
        for sample in dataset.samples:
            names.update(sample.prompts.keys())
        return sorted(names)

    def _to_dspy_examples(
        self,
        dataset: SingleMetricAnnotation,
        prompt_name: str,
        dspy: Any,
    ) -> List[Any]:
        """Convert annotated samples to DSPy Example objects."""
        examples = []
        for sample in dataset.samples:
            if not sample.is_accepted:
                continue
            if prompt_name not in sample.prompts:
                continue

            ann = sample.prompts[prompt_name]
            output = ann.edited_output if ann.edited_output else ann.prompt_output

            # Create example with input fields
            inputs = dict(ann.prompt_input)
            outputs = dict(output)
            combined = {**inputs, **outputs}

            example = dspy.Example(**combined).with_inputs(*inputs.keys())
            examples.append(example)

        return examples

    def _build_signature(
        self,
        dataset: SingleMetricAnnotation,
        prompt_name: str,
        dspy: Any,
    ) -> Any:
        """Build a DSPy Signature class from prompt annotations."""
        # Collect field names from annotations
        input_fields = set()
        output_fields = set()

        for sample in dataset.samples:
            if prompt_name not in sample.prompts:
                continue
            ann = sample.prompts[prompt_name]
            input_fields.update(ann.prompt_input.keys())
            output_data = ann.edited_output if ann.edited_output else ann.prompt_output
            output_fields.update(output_data.keys())

        # Build signature dynamically
        fields = {}
        for name in sorted(input_fields):
            fields[name] = dspy.InputField()
        for name in sorted(output_fields):
            fields[name] = dspy.OutputField()

        # Get initial instruction from first available annotation
        instruction = f"Evaluate the input and produce accurate output for {prompt_name}."
        for sample in dataset.samples:
            if prompt_name in sample.prompts:
                # Could extract from the prompt itself if available
                break

        signature_cls = type(
            f"{prompt_name}_Signature",
            (dspy.Signature,),
            {"__doc__": instruction, **fields},
        )
        return signature_cls

    @staticmethod
    def _create_dspy_metric(loss: Loss, metric_name: str) -> Callable:
        """Create a DSPy-compatible metric function from a Loss object."""
        def dspy_metric(example: Any, prediction: Any, trace: Any = None) -> float:
            # Extract values - DSPy convention: higher is better
            predicted_vals = list(prediction.values()) if hasattr(prediction, 'values') else [str(prediction)]
            actual_vals = list(example.values()) if hasattr(example, 'values') else [str(example)]

            try:
                loss_val = loss(predicted_vals[:1], actual_vals[:1])
                return -loss_val  # Negate: DSPy maximizes, we minimize loss
            except Exception:
                return 0.0

        return dspy_metric

    @staticmethod
    def _extract_instruction(optimized_module: Any, dspy: Any) -> str:
        """Extract the optimized instruction text from a DSPy module."""
        # Check signature instructions
        if hasattr(optimized_module, "signature"):
            sig = optimized_module.signature
            if hasattr(sig, "instructions") and sig.instructions:
                return str(sig.instructions)
            if hasattr(sig, "__doc__") and sig.__doc__:
                return str(sig.__doc__)

        # Check extended signature
        if hasattr(optimized_module, "extended_signature"):
            ext_sig = optimized_module.extended_signature
            if hasattr(ext_sig, "instructions") and ext_sig.instructions:
                return str(ext_sig.instructions)

        return "Evaluate the given input and provide an accurate assessment."

    def _get_default_instruction(self, dataset: SingleMetricAnnotation, prompt_name: str) -> str:
        """Return a default instruction as fallback."""
        return f"Evaluate the input carefully for {prompt_name} and provide an accurate score."

    def _generate_cache_key(
        self,
        dataset: SingleMetricAnnotation,
        loss: Loss,
        config: Dict[str, Any],
    ) -> str:
        """Generate a SHA256 cache key from optimization parameters."""
        key_data = {
            "metric_name": dataset.name,
            "num_samples": len(dataset),
            "loss_class": type(loss).__name__,
            "num_candidates": config.get("num_candidates", self.num_candidates),
            "max_bootstrapped_demos": config.get("max_bootstrapped_demos", self.max_bootstrapped_demos),
            "max_labeled_demos": config.get("max_labeled_demos", self.max_labeled_demos),
            "auto": config.get("auto", self.auto),
            "seed": config.get("seed", self.seed),
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()

    def _load_from_cache(self, cache_key: str) -> Optional[Dict[str, str]]:
        """Attempt to load cached optimization results."""
        if not self.cache_dir:
            return None
        cache_path = Path(self.cache_dir) / f"{cache_key}.json"
        if cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)
        return None

    def _save_to_cache(self, cache_key: str, result: Dict[str, str]) -> None:
        """Save optimization results to cache."""
        if not self.cache_dir:
            return
        cache_path = Path(self.cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        with open(cache_path / f"{cache_key}.json", "w") as f:
            json.dump(result, f, indent=2)
