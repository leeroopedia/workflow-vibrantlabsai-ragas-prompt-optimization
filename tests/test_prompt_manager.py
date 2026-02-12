"""Tests for the prompt manager."""

import tempfile
from pathlib import Path

from src.prompts.manager import PromptManager


class TestPromptManager:
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = PromptManager(storage_dir=tmpdir)
            prompts = {"prompt_a": "instruction A", "prompt_b": "instruction B"}
            manager.save(prompts, metric_name="test_metric")

            loaded = manager.load("test_metric")
            assert loaded == prompts

    def test_save_with_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = PromptManager(storage_dir=tmpdir)
            prompts = {"p": "inst"}
            manager.save(prompts, "test", metadata={"optimizer": "genetic"})
            loaded = manager.load("test")
            assert loaded == prompts

    def test_list_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = PromptManager(storage_dir=tmpdir)
            manager.save({"p": "a"}, "metric_a")
            manager.save({"p": "b"}, "metric_b")

            metrics = manager.list_metrics()
            assert "metric_a" in metrics
            assert "metric_b" in metrics

    def test_load_not_found(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = PromptManager(storage_dir=tmpdir)
            try:
                manager.load("nonexistent")
                assert False, "Should have raised FileNotFoundError"
            except FileNotFoundError:
                pass
