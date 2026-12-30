"""Check that only successful saves become visible in a model version store."""

import json
import random
from pathlib import Path
from unittest.mock import patch

import pytest

from src.fine_tuning_orchestrator import (
    FineTuneRequest,
    LocalNoOpBackend,
    ModelVersion,
    ModelVersionStore,
    TrainingExample,
)


def prepare_version(root, index, example_ids, manifests):
    expected_ids = example_ids.copy()
    examples = [
        TrainingExample(
            example_id=example_id,
            user_prompt=f"Repeat {example_id}",
            assistant_response=example_id,
            collected_at="2025-01-01T00:00:00+00:00",
            source="test",
        )
        for example_id in example_ids
    ]
    version = LocalNoOpBackend(str(root / "artifacts")).fine_tune(
        FineTuneRequest(run_id=f"b{index}", base_model="toy", training_examples=examples)
    )
    assert isinstance(version, ModelVersion)
    manifest = Path(version.artifact_location) / "manifest.json"
    manifests[manifest] = expected_ids
    assert json.loads(manifest.read_text())["training_example_ids"] == expected_ids
    assert version.training_example_ids == expected_ids
    # Give each run a distinct completion time even on a coarse clock.
    return version.model_copy(update={
        "started_at": "2025-01-02T00:00:00+00:00",
        "completed_at": f"2025-01-02T00:01:{index:02d}+00:00",
    })


def fail_save(store, version):
    real_open = open

    def fail_store_write(file, mode="r", *args, **kwargs):
        if mode == "w" and Path(file) == store.store_path:
            raise OSError("injected store write failure")
        return real_open(file, mode, *args, **kwargs)

    with patch("builtins.open", fail_store_write):
        with pytest.raises(OSError, match="injected store write failure"):
            store.save_model_version(version)


def check_store(store, saved, pending, manifests):
    for manifest, expected_ids in manifests.items():
        assert json.loads(manifest.read_text())["training_example_ids"] == expected_ids

    expected = sorted(saved, key=lambda version: version.completed_at, reverse=True)
    for reader in (ModelVersionStore(str(store.store_path)), store):
        assert reader.list_model_versions() == expected
        assert reader.get_latest_model_version() == (expected[0] if expected else None)
        for version in saved:
            assert reader.get_model_version(version.version_id) == version
        for version in pending:
            with pytest.raises(ValueError):
                reader.get_model_version(version.version_id)


def test_failed_first_save_leaves_empty_store(tmp_path):
    manifests = {}
    store = ModelVersionStore(str(tmp_path / "versions.json"))
    version = prepare_version(tmp_path, 0, ["p1"], manifests)
    assert version.version_id == "noop-b0"
    fail_save(store, version)
    check_store(store, [], [version], manifests)


def test_failed_save_preserves_previous_version_and_allows_retry(tmp_path):
    manifests = {}
    store = ModelVersionStore(str(tmp_path / "versions.json"))
    first = prepare_version(tmp_path, 0, ["p1"], manifests)
    store.save_model_version(first)
    check_store(store, [first], [], manifests)
    second = prepare_version(tmp_path, 1, ["p2", "p3"], manifests)
    fail_save(store, second)
    check_store(store, [first], [second], manifests)
    store.save_model_version(second)
    check_store(store, [first, second], [], manifests)


@pytest.mark.parametrize("seed", range(10))
def test_version_save_orders(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "versions.json"
    store = ModelVersionStore(str(path))
    manifests = {}
    saved = []
    pending = []
    batches = [["p1"], ["p2", "p1"], ["p3", "p2", "p4"]]

    for index in range(50):
        action = rng.choices(
            ["save", "fail", "retry", "duplicate", "reopen"],
            weights=[4, 3, 2 if pending else 0, 1 if saved else 0, 1],
        )[0]
        if action == "reopen":
            store = ModelVersionStore(str(path))
        elif action == "duplicate":
            with pytest.raises(ValueError):
                store.save_model_version(rng.choice(saved))
        elif action == "fail":
            version = prepare_version(tmp_path, index, rng.choice(batches), manifests)
            fail_save(store, version)
            pending.append(version)
        else:
            if action == "retry":
                version = pending.pop(rng.randrange(len(pending)))
            else:
                version = prepare_version(tmp_path, index, rng.choice(batches), manifests)
            store.save_model_version(version)
            saved.append(version)

        check_store(store, saved, pending, manifests)
