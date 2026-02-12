#!/usr/bin/env python3
"""
Run prompt optimization on an annotated evaluation dataset.

This is the primary entry point for the optimization workflow.
It loads annotated data, configures an optimizer, runs the optimization
loop, and saves the resulting optimized prompts.

Usage:
    python scripts/optimize.py --annotations data.json --optimizer genetic
    python scripts/optimize.py --annotations data.json --optimizer dspy --auto medium
    python scripts/optimize.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.optimization import InstructionConfig
from src.data.annotations import SingleMetricAnnotation
from src.losses.functions import BinaryMetricLoss, MSELoss
from src.optimizers.genetic import GeneticOptimizer
from src.prompts.manager import PromptManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--annotations",
        type=str,
        required=True,
        help="Path to the annotated dataset JSON file.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["genetic", "dspy"],
        default="genetic",
        help="Optimizer to use (default: genetic).",
    )
    parser.add_argument(
        "--loss",
        type=str,
        choices=["mse", "binary_accuracy", "binary_f1"],
        default="mse",
        help="Loss function (default: mse).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./optimized_prompts",
        help="Directory to save optimized prompts (default: ./optimized_prompts).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="LLM model name for optimization (default: gpt-4o-mini).",
    )

    # Genetic optimizer params
    parser.add_argument("--population-size", type=int, default=3, help="Genetic: population size (default: 3).")
    parser.add_argument("--num-generations", type=int, default=3, help="Genetic: number of generations (default: 3).")
    parser.add_argument("--sample-size", type=int, default=12, help="Genetic: samples per evaluation batch (default: 12).")

    # DSPy optimizer params
    parser.add_argument("--num-candidates", type=int, default=10, help="DSPy: number of candidates (default: 10).")
    parser.add_argument("--max-bootstrapped-demos", type=int, default=5, help="DSPy: max bootstrapped demos (default: 5).")
    parser.add_argument("--max-labeled-demos", type=int, default=5, help="DSPy: max labeled demos (default: 5).")
    parser.add_argument("--auto", type=str, choices=["light", "medium", "heavy"], default="light", help="DSPy: auto mode (default: light).")
    parser.add_argument("--seed", type=int, default=9, help="DSPy: random seed (default: 9).")

    return parser.parse_args()


def build_loss(loss_name: str):
    """Build a loss function from its name."""
    if loss_name == "mse":
        return MSELoss(reduction="mean")
    elif loss_name == "binary_accuracy":
        return BinaryMetricLoss(metric="accuracy")
    elif loss_name == "binary_f1":
        return BinaryMetricLoss(metric="f1_score")
    else:
        raise ValueError(f"Unknown loss: {loss_name}")


def main():
    args = parse_args()

    # Step 1: Load annotated dataset
    logger.info("Loading annotations from %s", args.annotations)
    dataset = SingleMetricAnnotation.from_json(args.annotations)
    logger.info("Loaded %d annotations for metric '%s'", len(dataset), dataset.name)

    # Step 2: Build loss function
    loss = build_loss(args.loss)
    logger.info("Using loss function: %s", loss)

    # Step 3: Create LLM caller
    logger.info("Creating LLM caller with model '%s'", args.model)
    from src.utils.llm import create_openai_caller
    llm_caller = create_openai_caller(model=args.model)

    # Step 4: Configure and run optimizer
    if args.optimizer == "genetic":
        optimizer = GeneticOptimizer()
        config = {
            "population_size": args.population_size,
            "num_generations": args.num_generations,
            "sample_size": args.sample_size,
        }
    else:
        from src.optimizers.dspy_optimizer import DSPyOptimizer
        optimizer = DSPyOptimizer(
            num_candidates=args.num_candidates,
            max_bootstrapped_demos=args.max_bootstrapped_demos,
            max_labeled_demos=args.max_labeled_demos,
            auto=args.auto,
            seed=args.seed,
        )
        config = {}

    logger.info("Running %s optimization...", args.optimizer)
    optimized_prompts = optimizer.optimize(
        dataset=dataset,
        loss=loss,
        config=config,
        llm_caller=llm_caller,
    )

    # Step 5: Save optimized prompts
    manager = PromptManager(storage_dir=args.output_dir)
    save_path = manager.save(
        prompts=optimized_prompts,
        metric_name=dataset.name,
        metadata={
            "optimizer": args.optimizer,
            "loss": args.loss,
            "model": args.model,
            "num_samples": len(dataset),
        },
    )

    logger.info("Optimized prompts saved to %s", save_path)

    # Print summary
    print("\n=== Optimization Complete ===")
    print(f"Metric: {dataset.name}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Prompts optimized: {len(optimized_prompts)}")
    for name, instruction in optimized_prompts.items():
        print(f"\n  {name}:")
        print(f"    {instruction[:120]}{'...' if len(instruction) > 120 else ''}")
    print(f"\nSaved to: {save_path}")


if __name__ == "__main__":
    main()
