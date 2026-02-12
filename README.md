# Ragas Prompt Optimization

> Systematically optimize LLM evaluation metric prompts using genetic algorithms or DSPy MIPROv2 for improved accuracy and alignment with human judgments.

## Overview

### What is this?

When evaluating LLM applications with [Ragas](https://github.com/explodinggradients/ragas), the built-in metrics use prompt templates to instruct an LLM judge. These default prompts work well in general, but may underperform on specific domains or produce inconsistent results. This workflow provides a data-driven approach to automatically improve those prompts using optimization algorithms.

### Why use this?

Manual prompt tuning is time-consuming, inconsistent, and hard to validate. This workflow replaces guesswork with systematic optimization:

- **Genetic optimizer** — Uses evolutionary algorithms (reverse engineering, crossover, mutation) for fast, lightweight prompt improvement. Works with as few as 10 annotated samples.
- **DSPy optimizer** — Leverages DSPy's MIPROv2 algorithm for comprehensive optimization of both instructions and few-shot demonstrations. Best with 50+ samples.

Typical improvements: +8–12% accuracy on metrics like Faithfulness.

### When to use this?

Use this workflow when:

- Built-in metric prompts produce inaccurate or inconsistent evaluations for your domain
- You have human-annotated data showing where the metric disagrees with expert judgment
- You want reproducible, version-controlled prompt improvements

**Example use cases:**

- Optimizing Faithfulness prompts for legal document evaluation
- Improving AnswerRelevancy scoring for domain-specific Q&A
- Tuning ContextPrecision prompts for scientific literature retrieval

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or compatible LLM provider)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vibrantlabsai-ragas-prompt-optimization.git
cd workflow-vibrantlabsai-ragas-prompt-optimization
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Validate your annotation data
python scripts/validate_annotations.py --file examples/sample_annotations.json

# 2. Run optimization (requires OPENAI_API_KEY)
export OPENAI_API_KEY="your-key-here"
python scripts/optimize.py \
  --annotations examples/sample_annotations.json \
  --optimizer genetic \
  --loss binary_accuracy

# 3. View optimized prompts
python scripts/deploy_prompts.py --metric faithfulness --show
```

---

## Project Structure

```
workflow-vibrantlabsai-ragas-prompt-optimization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default optimization parameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── annotations.py        # Annotation schema (SampleAnnotation, SingleMetricAnnotation)
│   ├── optimizers/
│   │   ├── __init__.py
│   │   ├── base.py               # Abstract Optimizer base class
│   │   ├── genetic.py            # Genetic/evolutionary optimizer
│   │   ├── dspy_optimizer.py     # DSPy MIPROv2 optimizer
│   │   └── utils.py              # Hamming distance and helpers
│   ├── losses/
│   │   ├── __init__.py
│   │   └── functions.py          # MSELoss, BinaryMetricLoss
│   ├── config/
│   │   ├── __init__.py
│   │   └── optimization.py       # InstructionConfig, DemonstrationConfig
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── manager.py            # Save, load, and apply optimized prompts
│   └── utils/
│       ├── __init__.py
│       └── llm.py                # LLM caller utilities (OpenAI, Ragas wrappers)
├── scripts/
│   ├── optimize.py               # Main optimization entry point
│   ├── deploy_prompts.py         # Deploy optimized prompts to Ragas metrics
│   └── validate_annotations.py   # Validate annotation data quality
├── examples/
│   ├── sample_annotations.json   # Example annotated dataset (12 samples)
│   └── ragas_integration.py      # End-to-end Ragas integration example
└── tests/
    ├── test_annotations.py       # Annotation schema tests
    ├── test_losses.py            # Loss function tests
    ├── test_utils.py             # Utility function tests
    └── test_prompt_manager.py    # Prompt manager tests
```

**Why this structure?** This is an optimization/ML workflow, so the code is organized by responsibility: data loading (`data/`), optimization algorithms (`optimizers/`), objective functions (`losses/`), configuration (`config/`), and output management (`prompts/`). Entry points in `scripts/` map to distinct workflow stages.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--optimizer` | Optimization algorithm: `genetic` or `dspy` | `genetic` |
| `--loss` | Loss function: `mse`, `binary_accuracy`, `binary_f1` | `mse` |
| `--model` | LLM model for optimization | `gpt-4o-mini` |
| `--output-dir` | Directory for saving optimized prompts | `./optimized_prompts` |

### Genetic Optimizer Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--population-size` | Number of candidate prompts per generation | `3` |
| `--num-generations` | Number of evolution cycles | `3` |
| `--sample-size` | Samples used per evaluation batch | `12` |

### DSPy Optimizer Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--num-candidates` | Number of instruction variants to explore | `10` |
| `--max-bootstrapped-demos` | Max auto-generated few-shot examples | `5` |
| `--max-labeled-demos` | Max human-labeled demonstrations | `5` |
| `--auto` | Optimization thoroughness: `light`, `medium`, `heavy` | `light` |
| `--seed` | Random seed for reproducibility | `9` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Annotated Data

Create a JSON file with annotated evaluation samples. Each sample needs:
- `metric_input` — the data the metric evaluates (question, response, context, etc.)
- `metric_output` — the ground truth score from a human expert
- `prompts` — per-prompt annotations showing what the LLM produced and optionally a corrected version

See `examples/sample_annotations.json` for the required format.

```json
{
  "name": "faithfulness",
  "samples": [
    {
      "metric_input": {"user_input": "...", "response": "...", "retrieved_contexts": ["..."]},
      "metric_output": 1.0,
      "prompts": {
        "nli_prompt": {
          "prompt_input": {"context": "...", "statements": ["..."]},
          "prompt_output": {"verdict": "yes", "reason": "..."},
          "edited_output": null
        }
      },
      "is_accepted": true
    }
  ]
}
```

#### 2. Validate Annotations

```bash
python scripts/validate_annotations.py --file your_annotations.json --verbose
```

This checks sample counts, distribution balance, prompt completeness, and other quality indicators.

#### 3. Run Optimization

**Genetic optimizer** (fast, fewer samples needed):
```bash
python scripts/optimize.py \
  --annotations your_annotations.json \
  --optimizer genetic \
  --loss binary_accuracy \
  --population-size 5 \
  --num-generations 5
```

**DSPy optimizer** (thorough, more samples needed):
```bash
python scripts/optimize.py \
  --annotations your_annotations.json \
  --optimizer dspy \
  --loss mse \
  --num-candidates 15 \
  --auto medium
```

#### 4. Deploy Optimized Prompts

```bash
# View what was optimized
python scripts/deploy_prompts.py --metric faithfulness --show

# List all available optimized metrics
python scripts/deploy_prompts.py --list-available
```

To use optimized prompts in your Ragas evaluation:

```python
from src.prompts.manager import PromptManager

manager = PromptManager(storage_dir="./optimized_prompts")
prompts = manager.load("faithfulness")

# Apply to a Ragas metric
from ragas.metrics import Faithfulness
metric = Faithfulness()
manager.apply_to_ragas_metric(metric, prompts)

# Use in evaluation
from ragas import evaluate
result = evaluate(dataset, metrics=[metric])
```

### Choosing an Optimizer

| Criterion | Genetic | DSPy |
|-----------|---------|------|
| Min samples | 10 | 5 (50+ recommended) |
| LLM calls | Tens | Hundreds |
| Optimizes | Instructions only | Instructions + demonstrations |
| Speed | Faster | Slower |
| Best for | Budget-constrained, quick iteration | Quality-critical, thorough optimization |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints and docstrings. No specific linter is enforced.

---

## References

- [Ragas Documentation](https://docs.ragas.io) — Full Ragas evaluation toolkit docs
- [Ragas Optimizer Guide](https://docs.ragas.io/en/latest/howtos/customizations/optimizers/) — Optimizer usage guide
- [Ragas GitHub Repository](https://github.com/explodinggradients/ragas) — Source implementation
- [DSPy MIPROv2](https://github.com/stanfordnlp/dspy) — DSPy optimization framework

---

## License

This project is provided under the Apache 2.0 License, consistent with the Ragas project.
