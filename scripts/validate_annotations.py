#!/usr/bin/env python3
"""
Validate an annotation dataset before running optimization.

Checks structure, field completeness, sample counts, and distribution
of ground truth scores to ensure the data is ready for optimization.

Usage:
    python scripts/validate_annotations.py --file annotations.json
    python scripts/validate_annotations.py --file annotations.json --verbose
    python scripts/validate_annotations.py --help
"""

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.annotations import SingleMetricAnnotation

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
        "--file",
        type=str,
        required=True,
        help="Path to the annotation JSON file to validate.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed per-sample validation info.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    file_path = Path(args.file)

    if not file_path.exists():
        logger.error("File not found: %s", file_path)
        sys.exit(1)

    # Load and parse
    logger.info("Validating annotations: %s", file_path)
    try:
        dataset = SingleMetricAnnotation.from_json(str(file_path))
    except Exception as e:
        logger.error("Failed to parse annotations: %s", e)
        sys.exit(1)

    issues = []
    warnings = []

    # Check basic structure
    print(f"\n=== Annotation Validation Report ===")
    print(f"File: {file_path}")
    print(f"Metric name: {dataset.name}")
    print(f"Total samples: {len(dataset)}")

    if len(dataset) == 0:
        issues.append("Dataset is empty — no samples found.")
    elif len(dataset) < 10:
        warnings.append(
            f"Only {len(dataset)} samples. GeneticOptimizer requires 10+, "
            f"DSPyOptimizer works best with 50+."
        )

    # Check accepted samples
    accepted = sum(1 for s in dataset.samples if s.is_accepted)
    rejected = len(dataset) - accepted
    print(f"Accepted samples: {accepted}")
    print(f"Rejected samples: {rejected}")

    if accepted < 10:
        warnings.append(f"Only {accepted} accepted samples. Consider annotating more.")

    # Check metric output distribution
    outputs = [s.metric_output for s in dataset.samples]
    output_counts = Counter(str(o) for o in outputs)
    print(f"\nMetric output distribution:")
    for val, count in sorted(output_counts.items()):
        pct = count / len(outputs) * 100
        bar = "#" * int(pct / 2)
        print(f"  {val}: {count} ({pct:.1f}%) {bar}")

    if len(output_counts) == 1:
        warnings.append("All samples have the same metric output — no diversity.")

    # Check prompt annotations
    prompt_names: set = set()
    samples_missing_prompts = 0
    for sample in dataset.samples:
        if not sample.prompts:
            samples_missing_prompts += 1
        prompt_names.update(sample.prompts.keys())

    print(f"\nPrompt names found: {sorted(prompt_names) if prompt_names else 'NONE'}")
    if samples_missing_prompts > 0:
        warnings.append(
            f"{samples_missing_prompts}/{len(dataset)} samples have no prompt annotations."
        )

    # Check for edited outputs
    edited_count = 0
    for sample in dataset.samples:
        for ann in sample.prompts.values():
            if ann.edited_output:
                edited_count += 1

    print(f"Annotations with edited outputs: {edited_count}")
    if edited_count == 0 and prompt_names:
        warnings.append("No edited outputs found. These help optimization quality.")

    # Verbose per-sample check
    if args.verbose and dataset.samples:
        print(f"\n--- Per-sample details (first 5) ---")
        for i, sample in enumerate(dataset.samples[:5]):
            print(f"\n  Sample {i}:")
            print(f"    metric_output: {sample.metric_output}")
            print(f"    is_accepted: {sample.is_accepted}")
            print(f"    metric_input keys: {list(sample.metric_input.keys())}")
            print(f"    prompts: {list(sample.prompts.keys())}")

    # Summary
    print(f"\n=== Summary ===")
    if issues:
        print("ERRORS:")
        for issue in issues:
            print(f"  [x] {issue}")
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print(f"  [!] {w}")
    if not issues and not warnings:
        print("All checks passed. Dataset is ready for optimization.")
    elif not issues:
        print("No critical errors. Review warnings above before proceeding.")
    else:
        print("Critical errors found. Fix these before running optimization.")
        sys.exit(1)


if __name__ == "__main__":
    main()
