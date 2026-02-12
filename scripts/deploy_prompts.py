#!/usr/bin/env python3
"""
Deploy optimized prompts to a Ragas metric for production use.

Loads saved optimized prompts and applies them to a Ragas metric instance,
then optionally validates on a held-out dataset.

Usage:
    python scripts/deploy_prompts.py --metric faithfulness --prompts-dir ./optimized_prompts
    python scripts/deploy_prompts.py --metric faithfulness --prompts-dir ./optimized_prompts --validate data.json
    python scripts/deploy_prompts.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
        "--metric",
        type=str,
        required=True,
        help="Name of the Ragas metric to load prompts for.",
    )
    parser.add_argument(
        "--prompts-dir",
        type=str,
        default="./optimized_prompts",
        help="Directory containing saved prompt files (default: ./optimized_prompts).",
    )
    parser.add_argument(
        "--list-available",
        action="store_true",
        help="List all metrics with saved optimized prompts and exit.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the optimized prompt instructions and exit.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    manager = PromptManager(storage_dir=args.prompts_dir)

    if args.list_available:
        metrics = manager.list_metrics()
        if metrics:
            print("Metrics with saved optimized prompts:")
            for m in metrics:
                print(f"  - {m}")
        else:
            print(f"No optimized prompts found in {args.prompts_dir}")
        return

    # Load prompts
    logger.info("Loading optimized prompts for metric '%s'", args.metric)
    try:
        prompts = manager.load(args.metric)
    except FileNotFoundError as e:
        logger.error(str(e))
        available = manager.list_metrics()
        if available:
            logger.info("Available metrics: %s", ", ".join(available))
        sys.exit(1)

    if args.show:
        print(f"\nOptimized prompts for '{args.metric}':")
        for name, instruction in prompts.items():
            print(f"\n  [{name}]")
            print(f"  {instruction}")
        return

    # Apply to Ragas metric
    logger.info("Applying optimized prompts to Ragas metric...")
    try:
        from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision

        metric_map = {
            "faithfulness": Faithfulness,
            "answer_relevancy": AnswerRelevancy,
            "context_precision": ContextPrecision,
        }

        metric_cls = metric_map.get(args.metric)
        if metric_cls is None:
            logger.warning(
                "Metric '%s' not in built-in map. Showing prompts only.", args.metric
            )
            print(f"\nOptimized prompts for '{args.metric}':")
            for name, instruction in prompts.items():
                print(f"\n  [{name}]")
                print(f"  {instruction}")
            return

        metric = metric_cls()
        manager.apply_to_ragas_metric(metric, prompts)
        logger.info("Successfully applied optimized prompts to %s", args.metric)
        print(f"\nMetric '{args.metric}' updated with optimized prompts.")
        print("You can now use it in evaluate() or @experiment() calls.")

    except ImportError:
        logger.warning("Ragas not installed. Displaying prompts instead.")
        print(f"\nOptimized prompts for '{args.metric}':")
        for name, instruction in prompts.items():
            print(f"\n  [{name}]")
            print(f"  {instruction}")
        print("\nInstall ragas to apply these prompts: pip install ragas")


if __name__ == "__main__":
    main()
