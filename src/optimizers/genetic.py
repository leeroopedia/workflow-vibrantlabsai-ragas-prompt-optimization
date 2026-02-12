"""Genetic optimizer for prompt instruction optimization.

Uses evolutionary algorithms (reverse engineering, crossover, mutation) to
discover improved prompt instructions from annotated evaluation data.

The optimization process has four stages:
1. Initialize population — reverse-engineer candidate instructions from examples
2. Feedback mutation — improve candidates using LLM-generated feedback
3. Crossover — breed new candidates from dissimilar parents
4. Fitness evaluation — score all candidates and select the best

This mirrors the Ragas GeneticOptimizer implementation.
"""

import logging
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.data.annotations import PromptAnnotation, SampleAnnotation, SingleMetricAnnotation
from src.losses.functions import Loss
from src.optimizers.base import Optimizer
from src.optimizers.utils import hamming_distance

logger = logging.getLogger(__name__)

# Default configuration values
DEFAULT_POPULATION_SIZE = 3
DEFAULT_NUM_GENERATIONS = 3
DEFAULT_SAMPLE_SIZE = 12


class GeneticOptimizer(Optimizer):
    """Optimize metric prompts using genetic/evolutionary algorithms.

    This optimizer treats each prompt instruction as an individual in a
    population and evolves them through:

    - **Reverse engineering**: Generate candidate instructions from input-output pairs
    - **Feedback mutation**: Improve instructions based on misclassification feedback
    - **Crossover**: Combine instructions from dissimilar parents
    - **Selection**: Keep the fittest (lowest loss) candidates

    Example:
        >>> optimizer = GeneticOptimizer()
        >>> optimized = optimizer.optimize(
        ...     dataset=annotations,
        ...     loss=BinaryMetricLoss(metric="accuracy"),
        ...     config={"population_size": 5, "num_generations": 3},
        ...     llm_caller=my_llm_function,
        ... )
        >>> print(optimized)
        {'faithfulness_prompt': 'Improved instruction text...'}
    """

    def optimize(
        self,
        dataset: SingleMetricAnnotation,
        loss: Loss,
        config: Dict[str, Any],
        llm_caller: Optional[Callable] = None,
    ) -> Dict[str, str]:
        """Run the genetic optimization loop.

        Args:
            dataset: Annotated samples (minimum 10 required).
            loss: Loss function for fitness evaluation.
            config: Hyperparameters:
                - population_size (int): Number of candidates per generation. Default: 3.
                - num_generations (int): Number of evolution cycles. Default: 3.
                - sample_size (int): Samples per evaluation batch. Default: 12.
            llm_caller: Function that takes a prompt string and returns a response.
                Required for reverse engineering, feedback, and crossover stages.

        Returns:
            Dictionary mapping prompt names to the best-found instruction strings.

        Raises:
            ValueError: If dataset has fewer than 10 samples or llm_caller is None.
        """
        if len(dataset) < 10:
            raise ValueError(
                f"GeneticOptimizer requires at least 10 annotated samples, "
                f"got {len(dataset)}."
            )
        if llm_caller is None:
            raise ValueError(
                "GeneticOptimizer requires an llm_caller function for "
                "reverse engineering, feedback mutation, and crossover."
            )

        population_size = config.get("population_size", DEFAULT_POPULATION_SIZE)
        num_generations = config.get("num_generations", DEFAULT_NUM_GENERATIONS)
        sample_size = config.get("sample_size", DEFAULT_SAMPLE_SIZE)

        # Discover prompt names from the dataset
        prompt_names = self._get_prompt_names(dataset)
        if not prompt_names:
            logger.warning("No prompt annotations found in dataset. Returning empty result.")
            return {}

        logger.info(
            "Starting genetic optimization: population_size=%d, "
            "num_generations=%d, prompts=%s",
            population_size, num_generations, prompt_names,
        )

        # Stage 1: Initialize population via reverse engineering
        logger.info("Stage 1: Initializing population via reverse engineering...")
        population = self._initialize_population(
            dataset, population_size, prompt_names, sample_size, llm_caller
        )
        logger.info("Initialized %d candidates.", len(population))

        # Evolve over generations
        for generation in range(num_generations):
            logger.info("Generation %d/%d", generation + 1, num_generations)

            # Stage 2: Feedback mutation
            logger.info("  Stage 2: Feedback mutation...")
            population = self._feedback_mutation(
                population, dataset, loss, sample_size, prompt_names, llm_caller
            )

            # Stage 3: Crossover
            logger.info("  Stage 3: Crossover mutation...")
            offspring = self._crossover_mutation(
                population, dataset, loss, sample_size, prompt_names, llm_caller
            )
            population.extend(offspring)

        # Stage 4: Final fitness evaluation
        logger.info("Stage 4: Evaluating final fitness...")
        best = self._evaluate_fitness(population, dataset, loss, prompt_names, llm_caller)

        logger.info("Optimization complete. Best candidate selected.")
        return best

    def _get_prompt_names(self, dataset: SingleMetricAnnotation) -> List[str]:
        """Extract unique prompt names from the annotated dataset."""
        names: set = set()
        for sample in dataset.samples:
            names.update(sample.prompts.keys())
        return sorted(names)

    def _initialize_population(
        self,
        dataset: SingleMetricAnnotation,
        population_size: int,
        prompt_names: List[str],
        sample_size: int,
        llm_caller: Callable,
    ) -> List[Dict[str, str]]:
        """Create initial population by reverse-engineering instructions from examples.

        Samples batches of annotated data and asks the LLM to infer what
        instruction could have produced the observed input-output pairs.
        """
        population: List[Dict[str, str]] = []

        for i in range(population_size):
            batch = dataset.sample(min(sample_size, len(dataset)))
            candidate = self._reverse_engineer_instruction(batch, prompt_names, llm_caller)
            population.append(candidate)
            logger.debug("  Candidate %d: %s", i, {k: v[:60] + "..." for k, v in candidate.items()})

        return population

    def _reverse_engineer_instruction(
        self,
        batch: SingleMetricAnnotation,
        prompt_names: List[str],
        llm_caller: Callable,
    ) -> Dict[str, str]:
        """Reverse-engineer a prompt instruction from input-output examples.

        Collects prompt input/output pairs and asks the LLM to generate an
        instruction that would produce similar outputs given the inputs.
        """
        result: Dict[str, str] = {}

        for prompt_name in prompt_names:
            examples = []
            for sample in batch.samples:
                if prompt_name in sample.prompts:
                    ann = sample.prompts[prompt_name]
                    output = ann.edited_output if ann.edited_output else ann.prompt_output
                    examples.append({"input": ann.prompt_input, "output": output})

            if not examples:
                result[prompt_name] = "Evaluate the given input carefully and provide an accurate assessment."
                continue

            # Build reverse-engineering prompt
            examples_text = "\n".join(
                f"  Input: {ex['input']}\n  Output: {ex['output']}"
                for ex in examples[:5]  # Limit examples to avoid token overflow
            )
            re_prompt = (
                "Given the following input-output examples from an evaluation metric, "
                "write a clear, concise instruction that would guide an LLM to produce "
                "outputs matching the pattern shown.\n\n"
                f"Examples:\n{examples_text}\n\n"
                "Write only the instruction text, nothing else:"
            )

            instruction = llm_caller(re_prompt)
            result[prompt_name] = instruction.strip()

        return result

    def _feedback_mutation(
        self,
        population: List[Dict[str, str]],
        dataset: SingleMetricAnnotation,
        loss: Loss,
        sample_size: int,
        prompt_names: List[str],
        llm_caller: Callable,
    ) -> List[Dict[str, str]]:
        """Improve each candidate using LLM-generated feedback on misclassifications."""
        improved: List[Dict[str, str]] = []

        for candidate in population:
            batch = dataset.sample(min(sample_size, len(dataset)))

            # Evaluate candidate on the batch
            predictions = self._evaluate_candidate(candidate, batch, prompt_names, llm_caller)

            # Find misclassified samples
            misclassified = []
            for sample, pred in zip(batch.samples, predictions):
                if str(pred) != str(sample.metric_output):
                    misclassified.append({
                        "input": sample.metric_input,
                        "predicted": pred,
                        "expected": sample.metric_output,
                    })

            if not misclassified:
                improved.append(candidate)
                continue

            # Generate feedback and improve
            new_candidate = dict(candidate)
            for prompt_name in prompt_names:
                feedback_text = "\n".join(
                    f"  Input: {m['input']}, Predicted: {m['predicted']}, Expected: {m['expected']}"
                    for m in misclassified[:3]
                )
                mutation_prompt = (
                    f"The following instruction is used for an evaluation metric:\n"
                    f'"{candidate.get(prompt_name, "")}"\n\n'
                    f"It produced incorrect results on these examples:\n{feedback_text}\n\n"
                    f"Provide an improved instruction that would handle these cases correctly. "
                    f"Write only the improved instruction text:"
                )
                new_instruction = llm_caller(mutation_prompt)
                new_candidate[prompt_name] = new_instruction.strip()

            improved.append(new_candidate)

        return improved

    def _crossover_mutation(
        self,
        population: List[Dict[str, str]],
        dataset: SingleMetricAnnotation,
        loss: Loss,
        sample_size: int,
        prompt_names: List[str],
        llm_caller: Callable,
    ) -> List[Dict[str, str]]:
        """Create offspring by crossing over instructions from dissimilar parents.

        Uses Hamming distance on prediction vectors to find the most
        dissimilar pairs, then combines their instructions via LLM.
        """
        if len(population) < 2:
            return []

        batch = dataset.sample(min(sample_size, len(dataset)))

        # Get prediction vectors for each candidate
        vectors = []
        for candidate in population:
            preds = self._evaluate_candidate(candidate, batch, prompt_names, llm_caller)
            # Convert to binary vector for Hamming distance
            binary = [1 if str(p) == str(s.metric_output) else 0 for p, s in zip(preds, batch.samples)]
            vectors.append(binary)

        # Pad vectors to same length
        max_len = max(len(v) for v in vectors)
        vectors_padded = [v + [0] * (max_len - len(v)) for v in vectors]
        np_vectors = np.array(vectors_padded)

        # Compute Hamming distances
        dist_matrix = hamming_distance(np_vectors)

        # Pair each candidate with its most dissimilar partner
        offspring: List[Dict[str, str]] = []
        used = set()

        for i in range(len(population)):
            if i in used:
                continue
            # Find most dissimilar unused partner
            best_j = -1
            best_dist = -1
            for j in range(len(population)):
                if j != i and j not in used and dist_matrix[i][j] > best_dist:
                    best_dist = dist_matrix[i][j]
                    best_j = j

            if best_j == -1:
                continue

            used.add(i)
            used.add(best_j)

            # Crossover the pair
            child = self._crossover_pair(
                population[i], population[best_j], prompt_names, llm_caller
            )
            offspring.append(child)

        return offspring

    def _crossover_pair(
        self,
        parent_a: Dict[str, str],
        parent_b: Dict[str, str],
        prompt_names: List[str],
        llm_caller: Callable,
    ) -> Dict[str, str]:
        """Cross over two parent instructions to produce a child."""
        child: Dict[str, str] = {}

        for prompt_name in prompt_names:
            instr_a = parent_a.get(prompt_name, "")
            instr_b = parent_b.get(prompt_name, "")

            crossover_prompt = (
                "Combine the best aspects of these two evaluation metric instructions "
                "into a single, improved instruction:\n\n"
                f"Instruction A: {instr_a}\n\n"
                f"Instruction B: {instr_b}\n\n"
                "Write only the combined instruction text:"
            )
            child[prompt_name] = llm_caller(crossover_prompt).strip()

        return child

    def _evaluate_fitness(
        self,
        population: List[Dict[str, str]],
        dataset: SingleMetricAnnotation,
        loss: Loss,
        prompt_names: List[str],
        llm_caller: Callable,
    ) -> Dict[str, str]:
        """Evaluate all candidates and return the one with the lowest loss."""
        best_candidate = population[0]
        best_loss = float("inf")

        for candidate in population:
            predictions = self._evaluate_candidate(candidate, dataset, prompt_names, llm_caller)
            actuals = [s.metric_output for s in dataset.samples]

            try:
                candidate_loss = loss(predictions, actuals)
            except Exception as e:
                logger.warning("Loss computation failed for candidate: %s", e)
                candidate_loss = float("inf")

            logger.debug(
                "  Candidate loss=%.4f: %s",
                candidate_loss,
                {k: v[:40] + "..." for k, v in candidate.items()},
            )

            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_candidate = candidate

        logger.info("Best fitness: loss=%.4f", best_loss)
        return best_candidate

    def _evaluate_candidate(
        self,
        candidate: Dict[str, str],
        dataset: SingleMetricAnnotation,
        prompt_names: List[str],
        llm_caller: Callable,
    ) -> List[Any]:
        """Evaluate a single candidate instruction set on the dataset.

        Asks the LLM to score each sample using the candidate's instructions.
        Returns a list of predicted metric values.
        """
        predictions = []

        for sample in dataset.samples:
            # Build evaluation prompt using the candidate's instructions
            input_text = "\n".join(f"  {k}: {v}" for k, v in sample.metric_input.items())
            instruction = " ".join(candidate.get(pn, "") for pn in prompt_names)

            eval_prompt = (
                f"Instruction: {instruction}\n\n"
                f"Evaluate the following input and provide only a numeric score "
                f"or label as output:\n{input_text}\n\n"
                f"Score:"
            )

            result = llm_caller(eval_prompt).strip()

            # Try to parse as float, fall back to string
            try:
                predictions.append(float(result))
            except ValueError:
                predictions.append(result)

        return predictions
