#!/usr/bin/env python3
"""
Example: Integrate optimized prompts with Ragas evaluation pipeline.

Shows how to optimize a metric's prompts and use them in a full
Ragas evaluation workflow.

Requirements:
    pip install ragas openai

Usage:
    export OPENAI_API_KEY="your-key-here"
    python examples/ragas_integration.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    """Demonstrate end-to-end prompt optimization with Ragas."""

    # ------------------------------------------------------------------
    # Step 1: Prepare annotated dataset
    # ------------------------------------------------------------------
    print("Step 1: Preparing annotated dataset...")

    from src.data.annotations import (
        PromptAnnotation,
        SampleAnnotation,
        SingleMetricAnnotation,
    )

    # Create annotations programmatically (or load from JSON)
    samples = []
    for i in range(15):
        is_faithful = i % 3 != 0  # Roughly 2/3 faithful
        samples.append(
            SampleAnnotation(
                metric_input={
                    "user_input": f"Question {i}",
                    "response": f"Answer {i} ({'faithful' if is_faithful else 'unfaithful'})",
                    "retrieved_contexts": [f"Context for question {i}"],
                },
                metric_output=1.0 if is_faithful else 0.0,
                prompts={
                    "nli_prompt": PromptAnnotation(
                        prompt_input={
                            "context": f"Context for question {i}",
                            "statements": [f"Statement from answer {i}"],
                        },
                        prompt_output={
                            "verdict": "yes" if is_faithful else "no",
                            "reason": f"Reason for sample {i}",
                        },
                    )
                },
                is_accepted=True,
            )
        )

    dataset = SingleMetricAnnotation(name="faithfulness", samples=samples)
    print(f"  Created {len(dataset)} annotations for '{dataset.name}'")

    # ------------------------------------------------------------------
    # Step 2: Select optimizer and configure
    # ------------------------------------------------------------------
    print("\nStep 2: Configuring optimizer...")

    from src.losses.functions import BinaryMetricLoss
    from src.optimizers.genetic import GeneticOptimizer

    optimizer = GeneticOptimizer()
    loss = BinaryMetricLoss(metric="accuracy")
    config = {
        "population_size": 2,
        "num_generations": 1,
        "sample_size": 8,
    }
    print(f"  Optimizer: GeneticOptimizer")
    print(f"  Loss: {loss}")
    print(f"  Config: {config}")

    # ------------------------------------------------------------------
    # Step 3: Run optimization (requires OpenAI API key)
    # ------------------------------------------------------------------
    print("\nStep 3: Running optimization...")

    try:
        from src.utils.llm import create_openai_caller

        llm_caller = create_openai_caller(model="gpt-4o-mini")
        optimized = optimizer.optimize(
            dataset=dataset,
            loss=loss,
            config=config,
            llm_caller=llm_caller,
        )
        print(f"  Optimized {len(optimized)} prompts!")
    except (ImportError, ValueError) as e:
        print(f"  Skipping optimization (requires OpenAI API key): {e}")
        optimized = {"nli_prompt": "Evaluate faithfulness by checking NLI."}

    # ------------------------------------------------------------------
    # Step 4: Save optimized prompts
    # ------------------------------------------------------------------
    print("\nStep 4: Saving optimized prompts...")

    from src.prompts.manager import PromptManager

    manager = PromptManager(storage_dir="./optimized_prompts")
    save_path = manager.save(optimized, metric_name="faithfulness")
    print(f"  Saved to: {save_path}")

    # ------------------------------------------------------------------
    # Step 5: Deploy to Ragas metric
    # ------------------------------------------------------------------
    print("\nStep 5: Deploying to Ragas metric...")

    try:
        from ragas.metrics import Faithfulness

        metric = Faithfulness()
        manager.apply_to_ragas_metric(metric, optimized)
        print("  Successfully applied optimized prompts to Faithfulness metric!")
        print("  The metric is now ready for use with evaluate() or @experiment().")
    except ImportError:
        print("  Ragas not installed. Install with: pip install ragas")
        print("  Optimized prompts are saved and ready for deployment.")

    print("\nDone!")


if __name__ == "__main__":
    main()
