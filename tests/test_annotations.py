"""Tests for the annotation data structures."""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.annotations import (
    PromptAnnotation,
    SampleAnnotation,
    SingleMetricAnnotation,
)


def _make_sample(metric_output: float = 1.0, accepted: bool = True) -> SampleAnnotation:
    return SampleAnnotation(
        metric_input={"question": "test?", "response": "test."},
        metric_output=metric_output,
        prompts={
            "prompt_a": PromptAnnotation(
                prompt_input={"context": "ctx"},
                prompt_output={"verdict": "yes"},
            )
        },
        is_accepted=accepted,
    )


def _make_dataset(n: int = 12) -> SingleMetricAnnotation:
    samples = [_make_sample(metric_output=float(i % 2)) for i in range(n)]
    return SingleMetricAnnotation(name="test_metric", samples=samples)


class TestPromptAnnotation:
    def test_basic_creation(self):
        ann = PromptAnnotation(
            prompt_input={"key": "value"},
            prompt_output={"verdict": "yes"},
        )
        assert ann.prompt_input == {"key": "value"}
        assert ann.edited_output is None

    def test_with_edited_output(self):
        ann = PromptAnnotation(
            prompt_input={"key": "value"},
            prompt_output={"verdict": "no"},
            edited_output={"verdict": "yes"},
        )
        assert ann.edited_output == {"verdict": "yes"}


class TestSampleAnnotation:
    def test_basic_creation(self):
        sample = _make_sample()
        assert sample.metric_output == 1.0
        assert sample.is_accepted is True
        assert "prompt_a" in sample.prompts

    def test_default_values(self):
        sample = SampleAnnotation(
            metric_input={"q": "test"},
            metric_output=0.5,
        )
        assert sample.prompts == {}
        assert sample.is_accepted is True
        assert sample.target is None


class TestSingleMetricAnnotation:
    def test_len(self):
        dataset = _make_dataset(5)
        assert len(dataset) == 5

    def test_iter(self):
        dataset = _make_dataset(3)
        items = list(dataset)
        assert len(items) == 3

    def test_getitem(self):
        dataset = _make_dataset(3)
        assert dataset[0].metric_output == 0.0
        assert dataset[1].metric_output == 1.0

    def test_filter(self):
        dataset = _make_dataset(10)
        filtered = dataset.filter(lambda s: s.metric_output == 1.0)
        assert all(s.metric_output == 1.0 for s in filtered)

    def test_sample(self):
        dataset = _make_dataset(20)
        sampled = dataset.sample(5)
        assert len(sampled) == 5

    def test_sample_larger_than_dataset(self):
        dataset = _make_dataset(3)
        sampled = dataset.sample(10)
        assert len(sampled) == 3

    def test_batch(self):
        dataset = _make_dataset(10)
        batches = dataset.batch(3)
        assert len(batches) == 4  # 3+3+3+1
        assert len(batches[-1]) == 1

    def test_batch_drop_last(self):
        dataset = _make_dataset(10)
        batches = dataset.batch(3, drop_last_batch=True)
        assert len(batches) == 3

    def test_get_prompt_annotations(self):
        dataset = _make_dataset(5)
        prompt_anns = dataset.get_prompt_annotations()
        assert "prompt_a" in prompt_anns
        assert len(prompt_anns["prompt_a"]) == 5

    def test_to_evaluation_dataset(self):
        dataset = _make_dataset(3)
        eval_data = dataset.to_evaluation_dataset()
        assert len(eval_data) == 3
        assert "question" in eval_data[0]

    def test_select(self):
        dataset = _make_dataset(5)
        subset = dataset.select([0, 2, 4])
        assert len(subset) == 3

    def test_from_json(self):
        dataset = _make_dataset(5)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(dataset.model_dump(), f)
            f.flush()
            loaded = SingleMetricAnnotation.from_json(f.name)
        assert len(loaded) == 5
        assert loaded.name == "test_metric"

    def test_from_json_not_found(self):
        with pytest.raises(FileNotFoundError):
            SingleMetricAnnotation.from_json("/nonexistent/path.json")
