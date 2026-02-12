"""Prompt manager for saving, loading, and applying optimized prompts.

Handles serialization of optimized prompt instructions to JSON files
for version control, sharing, and production deployment.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class PromptManager:
    """Manage optimized prompt storage and retrieval.

    Provides a unified interface for saving optimized prompts to disk,
    loading them back, and applying them to Ragas metric objects.

    Example:
        >>> manager = PromptManager(storage_dir="./optimized_prompts")
        >>> manager.save(optimized_prompts, metric_name="faithfulness")
        >>> loaded = manager.load(metric_name="faithfulness")
        >>> print(loaded)
        {'nli_prompt': 'Optimized instruction...'}
    """

    def __init__(self, storage_dir: str = "./optimized_prompts"):
        """Initialize the prompt manager.

        Args:
            storage_dir: Directory for storing prompt JSON files.
        """
        self.storage_dir = Path(storage_dir)

    def save(
        self,
        prompts: Dict[str, str],
        metric_name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save optimized prompts to a JSON file.

        Args:
            prompts: Dictionary mapping prompt names to instruction strings.
            metric_name: Name of the metric these prompts belong to.
            metadata: Optional metadata (optimizer type, loss, timestamp, etc.).

        Returns:
            Path to the saved JSON file.
        """
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        file_path = self.storage_dir / f"{metric_name}_prompts.json"

        data = {
            "metric_name": metric_name,
            "prompts": prompts,
        }
        if metadata:
            data["metadata"] = metadata

        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info("Saved optimized prompts to %s", file_path)
        return file_path

    def load(self, metric_name: str) -> Dict[str, str]:
        """Load optimized prompts from a JSON file.

        Args:
            metric_name: Name of the metric to load prompts for.

        Returns:
            Dictionary mapping prompt names to instruction strings.

        Raises:
            FileNotFoundError: If no saved prompts exist for this metric.
        """
        file_path = self.storage_dir / f"{metric_name}_prompts.json"
        if not file_path.exists():
            raise FileNotFoundError(
                f"No saved prompts found for metric '{metric_name}' "
                f"at {file_path}"
            )

        with open(file_path) as f:
            data = json.load(f)

        prompts = data.get("prompts", {})
        logger.info("Loaded %d optimized prompts for '%s'", len(prompts), metric_name)
        return prompts

    def list_metrics(self) -> list:
        """List all metrics with saved optimized prompts.

        Returns:
            List of metric names that have saved prompt files.
        """
        if not self.storage_dir.exists():
            return []

        metrics = []
        for path in self.storage_dir.glob("*_prompts.json"):
            name = path.stem.replace("_prompts", "")
            metrics.append(name)
        return sorted(metrics)

    def apply_to_ragas_metric(
        self,
        metric: Any,
        prompts: Optional[Dict[str, str]] = None,
        metric_name: Optional[str] = None,
    ) -> Any:
        """Apply optimized prompts to a Ragas metric object.

        Either provide the prompts dict directly, or specify the metric_name
        to load from disk.

        Args:
            metric: A Ragas metric object with a PromptMixin (has set_prompts/get_prompts).
            prompts: Pre-loaded prompt dictionary. If None, loads from disk.
            metric_name: Metric name for loading from disk. Defaults to metric.name.

        Returns:
            The metric object with updated prompts.

        Raises:
            ValueError: If metric doesn't support prompt modification.
        """
        if prompts is None:
            name = metric_name or getattr(metric, "name", None)
            if name is None:
                raise ValueError("Must provide prompts or metric_name for loading")
            prompts = self.load(name)

        # Apply via Ragas PromptMixin if available
        if hasattr(metric, "get_prompts") and hasattr(metric, "set_prompts"):
            current_prompts = metric.get_prompts()
            for prompt_name, instruction in prompts.items():
                if prompt_name in current_prompts:
                    prompt_obj = current_prompts[prompt_name]
                    if hasattr(prompt_obj, "instruction"):
                        prompt_obj.instruction = instruction
                        logger.info("Updated prompt '%s' instruction", prompt_name)
            metric.set_prompts(**current_prompts)
        elif hasattr(metric, "prompts"):
            # Direct prompt dict attribute
            for prompt_name, instruction in prompts.items():
                if prompt_name in metric.prompts:
                    if hasattr(metric.prompts[prompt_name], "instruction"):
                        metric.prompts[prompt_name].instruction = instruction
        else:
            raise ValueError(
                f"Metric {type(metric).__name__} does not support prompt modification. "
                f"Expected get_prompts/set_prompts methods or a 'prompts' attribute."
            )

        return metric
