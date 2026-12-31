"""Check the optional dependency and lazy loading of the standalone semantic evaluator."""

import re
import tomllib
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch


def _requirement_names(requirements: list[str]) -> set[str]:
    names = (re.split(r"[^\w.-]", req.strip(), maxsplit=1)[0] for req in requirements)
    return {re.sub(r"[-_.]+", "-", name).lower() for name in names}


class TestSemanticMLExtra(TestCase):
    def test_sentence_transformers_is_optional(self):
        with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as metadata:
            project = tomllib.load(metadata)["project"]

        self.assertIn("sentence-transformers", _requirement_names(project["optional-dependencies"]["ml"]))
        self.assertNotIn("sentence-transformers", _requirement_names(project["dependencies"]))

    def test_identical_outputs_with_lazy_model(self):
        from apprentice.evaluators import SemanticSimilarityEvaluator, TaskEvaluatorConfig, TaskResponse

        text = "A blue kite flies over the hill."
        local = TaskResponse(task_id="sample", output=text, timestamp="2025-01-01T00:00:00Z")
        remote = TaskResponse(task_id="sample", output=text, timestamp="2025-01-01T00:00:01Z")
        config = TaskEvaluatorConfig(evaluator_type="semantic_similarity")

        sentence_transformers = Mock()
        model = sentence_transformers.SentenceTransformer.return_value
        model.encode.return_value.tolist.return_value = [[1.0, 0.0], [1.0, 0.0]]
        with patch.dict("sys.modules", {"sentence_transformers": sentence_transformers}):
            evaluator = SemanticSimilarityEvaluator()
            sentence_transformers.SentenceTransformer.assert_not_called()
            result = evaluator.evaluate(local, remote, config)

        sentence_transformers.SentenceTransformer.assert_called_once_with(config.model_name)
        model.encode.assert_called_once_with([text, text])
        self.assertIsNone(result.error)
        self.assertEqual(result.score, 1.0)
