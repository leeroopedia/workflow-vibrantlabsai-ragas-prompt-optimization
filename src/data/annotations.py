"""Annotation schema for metric prompt optimization.

Defines the data structures for human-annotated evaluation samples used to
train and optimize metric prompts. These structures mirror the Ragas
SingleMetricAnnotation schema.
"""

import json
import logging
import random
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class PromptAnnotation(BaseModel):
    """Annotation for a single prompt invocation within a metric evaluation.

    Captures the prompt's input, the LLM's raw output, and optionally a
    human-corrected output.

    Attributes:
        prompt_input: The inputs passed to the prompt template.
        prompt_output: The LLM's generated output for this prompt.
        edited_output: Human-corrected version of prompt_output, if available.
    """

    prompt_input: Dict[str, Any]
    prompt_output: Dict[str, Any]
    edited_output: Optional[Dict[str, Any]] = None


class SampleAnnotation(BaseModel):
    """A single annotated evaluation sample with ground truth scoring.

    Attributes:
        metric_input: Input data for the metric (e.g., question, response, context).
        metric_output: Ground truth metric score assigned by a human annotator.
        prompts: Per-prompt annotations keyed by prompt name.
        is_accepted: Whether a human has accepted/validated this annotation.
        target: Optional additional target value for the sample.
    """

    metric_input: Dict[str, Any]
    metric_output: float
    prompts: Dict[str, PromptAnnotation] = Field(default_factory=dict)
    is_accepted: bool = True
    target: Optional[float] = None


class SingleMetricAnnotation(BaseModel):
    """A collection of annotated samples for a single evaluation metric.

    Provides utilities for sampling, filtering, batching, and conversion
    needed during the optimization process.

    Attributes:
        name: The metric name these annotations belong to.
        samples: List of annotated samples.
    """

    name: str
    samples: List[SampleAnnotation] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[SampleAnnotation]:
        return iter(self.samples)

    def __getitem__(self, idx: int) -> SampleAnnotation:
        return self.samples[idx]

    def to_evaluation_dataset(self) -> List[Dict[str, Any]]:
        """Convert annotations to a list of metric input dictionaries.

        Returns:
            List of dictionaries containing the metric_input fields from each sample.
        """
        return [sample.metric_input for sample in self.samples]

    def select(self, indices: List[int]) -> "SingleMetricAnnotation":
        """Select a subset of samples by index.

        Args:
            indices: List of sample indices to include.

        Returns:
            New SingleMetricAnnotation containing only the selected samples.
        """
        selected = [self.samples[i] for i in indices if i < len(self.samples)]
        return SingleMetricAnnotation(name=self.name, samples=selected)

    def filter(self, function: Callable[[SampleAnnotation], bool]) -> "SingleMetricAnnotation":
        """Filter samples using a predicate function.

        Args:
            function: Callable that takes a SampleAnnotation and returns True to keep it.

        Returns:
            New SingleMetricAnnotation with only matching samples.
        """
        filtered = [s for s in self.samples if function(s)]
        return SingleMetricAnnotation(name=self.name, samples=filtered)

    def sample(
        self,
        n: int,
        stratify_key: Optional[str] = None,
    ) -> "SingleMetricAnnotation":
        """Random or stratified sampling of annotations.

        Args:
            n: Number of samples to draw.
            stratify_key: If set, stratify by this attribute of SampleAnnotation
                (e.g., 'metric_output'). Ensures balanced sampling across values.

        Returns:
            New SingleMetricAnnotation with the sampled subset.
        """
        if n >= len(self.samples):
            return SingleMetricAnnotation(name=self.name, samples=list(self.samples))

        if stratify_key is None:
            chosen = random.sample(self.samples, n)
            return SingleMetricAnnotation(name=self.name, samples=chosen)

        # Group by stratify_key value
        groups: Dict[Any, List[SampleAnnotation]] = {}
        for s in self.samples:
            key_val = getattr(s, stratify_key, None) if hasattr(s, stratify_key) else s.metric_input.get(stratify_key)
            groups.setdefault(key_val, []).append(s)

        # Sample proportionally from each group
        chosen: List[SampleAnnotation] = []
        per_group = max(1, n // len(groups))
        for group_samples in groups.values():
            take = min(per_group, len(group_samples))
            chosen.extend(random.sample(group_samples, take))

        # Fill up remaining slots
        remaining = n - len(chosen)
        if remaining > 0:
            pool = [s for s in self.samples if s not in chosen]
            if pool:
                chosen.extend(random.sample(pool, min(remaining, len(pool))))

        return SingleMetricAnnotation(name=self.name, samples=chosen[:n])

    def batch(
        self,
        batch_size: int,
        drop_last_batch: bool = False,
    ) -> List["SingleMetricAnnotation"]:
        """Split samples into fixed-size batches.

        Args:
            batch_size: Number of samples per batch.
            drop_last_batch: If True, discard the final batch when it's smaller than batch_size.

        Returns:
            List of SingleMetricAnnotation objects, one per batch.
        """
        batches = []
        for i in range(0, len(self.samples), batch_size):
            batch = self.samples[i : i + batch_size]
            if drop_last_batch and len(batch) < batch_size:
                break
            batches.append(SingleMetricAnnotation(name=self.name, samples=batch))
        return batches

    def get_prompt_annotations(self) -> Dict[str, List[PromptAnnotation]]:
        """Extract all prompt annotations grouped by prompt name.

        Returns:
            Dictionary mapping prompt names to lists of PromptAnnotation objects.
        """
        result: Dict[str, List[PromptAnnotation]] = {}
        for sample in self.samples:
            for prompt_name, prompt_ann in sample.prompts.items():
                result.setdefault(prompt_name, []).append(prompt_ann)
        return result

    @classmethod
    def from_json(cls, path: str) -> "SingleMetricAnnotation":
        """Load annotations from a JSON file.

        The JSON file should contain an object with keys:
        - 'name': metric name string
        - 'samples': list of SampleAnnotation-compatible dicts

        Args:
            path: Path to the JSON file.

        Returns:
            SingleMetricAnnotation instance.

        Raises:
            FileNotFoundError: If the path does not exist.
            ValueError: If the JSON structure is invalid.
        """
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {path}")

        with open(file_path) as f:
            data = json.load(f)

        if isinstance(data, dict) and "name" in data:
            return cls(**data)

        # Handle flat list format: treat as samples with inferred name
        if isinstance(data, list):
            return cls(name="unknown", samples=[SampleAnnotation(**s) for s in data])

        # Handle multi-metric format: {metric_name: [samples]}
        if isinstance(data, dict):
            for metric_name, samples_data in data.items():
                if isinstance(samples_data, list):
                    samples = [SampleAnnotation(**s) for s in samples_data]
                    return cls(name=metric_name, samples=samples)

        raise ValueError(f"Unrecognized annotation format in {path}")
