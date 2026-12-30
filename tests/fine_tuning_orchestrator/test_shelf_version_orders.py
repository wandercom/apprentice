"""Check that only successful saves become visible in a model version store."""

import fcntl
import json
import os
import random
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from src.fine_tuning_orchestrator import FineTuneRequest, LocalNoOpBackend, ModelVersion, ModelVersionStore, TrainingExample


@pytest.fixture
def manifests(): return {}


@pytest.fixture
def store(tmp_path): return ModelVersionStore(str(tmp_path / "versions.json"))


def prepare_version(root, index, example_ids, manifests):
    expected_ids = example_ids.copy()
    examples = [TrainingExample(example_id=eid, user_prompt=f"Repeat {eid}", assistant_response=eid,
                                collected_at="2025-01-01T00:00:00+00:00", source="test") for eid in example_ids]
    request = FineTuneRequest(run_id=f"b{index}", base_model="toy", training_examples=examples)
    version = LocalNoOpBackend(str(root / "artifacts")).fine_tune(request)
    assert isinstance(version, ModelVersion)
    manifest = Path(version.artifact_location) / "manifest.json"
    manifests[manifest] = expected_ids
    assert json.loads(manifest.read_text())["training_example_ids"] == expected_ids
    assert version.training_example_ids == expected_ids
    return version.model_copy(update={"started_at": "2025-01-02T00:00:00+00:00", "completed_at": f"2025-01-02T00:01:{index:02d}+00:00"})


def prepare_pair(tmp_path, manifests):
    return [prepare_version(tmp_path, i, [name], manifests) for i, name in enumerate(("p1", "p2"))]


def save_version(store, expected):
    submitted = expected.model_copy(deep=True)
    try:
        store.save_model_version(submitted)
    finally:
        assert submitted == expected


def fail_save(store, version):
    real_open, real_os_open = open, os.open
    def in_store_directory(file):
        return not isinstance(file, int) and Path(os.fsdecode(file)).parent == store.store_path.parent
    def fail_store_write(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+") and in_store_directory(file):
            raise OSError("injected store write failure")
        return real_open(file, mode, *args, **kwargs)
    def fail_descriptor_write(path, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) and in_store_directory(path):
            raise OSError("injected store write failure")
        return real_os_open(path, flags, *args, **kwargs)

    with patch("builtins.open", fail_store_write), patch("io.open", fail_store_write), patch("os.open", fail_descriptor_write):
        with pytest.raises(OSError, match="injected store write failure"):
            save_version(store, version)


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


@pytest.mark.parametrize("mask,keep_mask,target", [
    (0o222, False, None), (None, False, None), (0o777, False, "os.fchmod"), *((m, k, "json.dump") for m in (0o222, 0o777) for k in (False, True)),
])
def test_failed_first_save_leaves_empty_store(store, tmp_path, manifests, mask, keep_mask, target):
    version = prepare_version(tmp_path, 0, ["p1"], manifests)
    assert version.version_id == "noop-b0"
    with ExitStack() as cleanup:
        if mask is None:
            fail_save(store, version)
        else:
            cleanup.callback(os.umask, os.umask(mask))
            if target is None:
                store = ModelVersionStore(str(tmp_path / "new" / "nested" / "versions.json"))
            with patch(target, side_effect=OSError("write failed")) if target else nullcontext(), pytest.raises(OSError, match="write failed" if target else None):
                save_version(store, version)
            if not keep_mask:
                cleanup.close()
        check_store(store, [], [version], manifests)
        save_version(store, version)
        check_store(store, [version], [], manifests)
        assert stat.S_IMODE(store.store_path.stat().st_mode) == 0o600


@pytest.mark.parametrize("name", ["versions.json", "v" * 250 + ".json"])
def test_failed_save_preserves_previous_version_and_allows_retry(tmp_path, manifests, name):
    store = ModelVersionStore(str(tmp_path / name))
    first = prepare_version(tmp_path, 0, ["p1"], manifests)
    save_version(store, first)
    check_store(store, [first], [], manifests)
    second = prepare_version(tmp_path, 1, ["p2", "p3"], manifests)
    fail_save(store, second)
    check_store(store, [first], [second], manifests)
    save_version(store, second)
    check_store(store, [first, second], [], manifests)
    third = prepare_version(tmp_path, 2, ["p4"], manifests)
    third.metadata["shape"] = (2, 3)
    save_version(store, third)
    fourth = prepare_version(tmp_path, 3, ["p5"], manifests)
    fail_save(store, fourth)
    assert store.get_model_version(third.version_id) == third
    save_version(store, fourth)
    assert store.get_model_version(third.version_id) == third


@pytest.mark.parametrize("revoke", [False, True])
def test_save_preserves_existing_store_permissions(store, tmp_path, manifests, revoke):
    first, second = prepare_pair(tmp_path, manifests)
    save_version(store, first)
    store.store_path.chmod(0o640)

    def revoke_after_replace(src, dst, replace=os.replace):
        replace(src, dst)
        tmp_path.chmod(0o400)

    try:
        with patch("os.replace", revoke_after_replace) if revoke else nullcontext():
            save_version(store, second)
    finally:
        tmp_path.chmod(0o700)
    assert stat.S_IMODE(store.store_path.stat().st_mode) == 0o640
    check_store(store, [first, second], [], manifests)


def test_read_only_store_rejects_save_until_writable(store, tmp_path, manifests):
    first, second = prepare_pair(tmp_path, manifests)
    save_version(store, first)
    store.store_path.chmod(0o444)
    with pytest.raises(OSError):
        save_version(store, second)
    check_store(store, [first], [second], manifests)
    store.store_path.chmod(0o600)
    save_version(store, second)
    check_store(store, [first, second], [], manifests)


def test_retry_preserves_intervening_save_from_another_store(store, tmp_path, manifests):
    other = ModelVersionStore(str(store.store_path))
    first, second = prepare_pair(tmp_path, manifests)
    fail_save(store, first)
    check_store(store, [], [first], manifests)
    alias = ModelVersionStore(str(tmp_path / "VERSIONS.json"))
    flock = fcntl.flock
    with alias._storage.locked(), patch("fcntl.flock", lambda fd, op: flock(fd, op | fcntl.LOCK_NB)), pytest.raises(BlockingIOError):
        save_version(store, first)
    save_version(other, second)
    check_store(other, [second], [first], manifests)
    save_version(store, first)
    check_store(store, [first, second], [], manifests)


@pytest.mark.parametrize("search_only", [False, True])
def test_failed_save_refreshes_records_from_another_store(tmp_path, manifests, search_only):
    store = ModelVersionStore(str(tmp_path / "store" / "versions.json"))
    first, second = prepare_pair(tmp_path, manifests)
    save_version(ModelVersionStore(str(store.store_path)), first)
    try:
        if search_only:
            store.store_path.parent.chmod(0o100)
            with pytest.raises(OSError):
                save_version(store, second)
        else:
            fail_save(store, second)
        check_store(store, [first], [second], manifests)
    finally:
        store.store_path.parent.chmod(0o700)
    save_version(store, second)
    check_store(store, [first, second], [], manifests)


@pytest.mark.parametrize("directory", ["store", "missing/.."])
def test_save_and_reopen_in_directory(tmp_path, manifests, directory):
    root, version = tmp_path / directory, prepare_version(tmp_path, 0, ["p1"], manifests)
    if directory == "store":
        root.mkdir(mode=0o300)
    try:
        store = ModelVersionStore(str(root / "versions.json"))
        save_version(store, version)
        assert (root / "versions.json").is_file()
        check_store(store, [version], [], manifests)
    finally:
        if directory == "store":
            root.chmod(0o700)


def test_lock_close_error_after_commit(store, tmp_path, manifests):
    version = prepare_version(tmp_path, 0, ["p1"], manifests)

    @contextmanager
    def faulty_open(path, mode, original=Path.open):
        with original(path, mode) as stream:
            yield stream
        assert path.suffix == ".lock"
        raise OSError("lock close failed")

    with patch.object(Path, "open", faulty_open):
        save_version(store, version)
    check_store(store, [version], [], manifests)


@pytest.mark.parametrize("destination", ["versions.json", "missing/../versions.json"])
def test_save_through_relative_symlink_updates_backing_store(tmp_path, manifests, destination):
    first, second = prepare_pair(tmp_path, manifests)
    save_version(ModelVersionStore(str(tmp_path / "versions.json")), first)
    link = tmp_path / "current.json"
    link.symlink_to(destination)
    store = ModelVersionStore(str(link))
    save_version(store, second)
    assert link.is_symlink() and link.is_file()
    check_store(ModelVersionStore(str(link)), [first, second], [], manifests)
    check_store(store, [first, second], [], manifests)
    check_store(ModelVersionStore(str(tmp_path / "versions.json")), [first, second], [], manifests)
    link.unlink()
    link.symlink_to("rotated.json")
    third = prepare_version(tmp_path, 2, ["p3"], manifests)
    save_version(ModelVersionStore(str(link)), third)
    save_version(store, first)
    check_store(store, [first, third], [second], manifests)


@pytest.mark.parametrize("failure", [False, True])
def test_overlapping_saves_preserve_successes(store, tmp_path, manifests, failure):
    first, second = prepare_pair(tmp_path, manifests)
    paused, resume = Event(), Event()
    original_save, original_load = store._save, store._load

    def pause_first(*args):
        if not paused.is_set():
            if failure:
                raise OSError("lock unavailable")
            pause()
        original_save(*args)
    def delayed_load():
        snapshot = original_load()
        if failure and not paused.is_set():
            pause()
        return snapshot
    def pause():
        paused.set()
        assert resume.wait(5)

    with patch.object(store, "_save", pause_first), patch.object(store, "_load", delayed_load), ThreadPoolExecutor(2) as pool:
        pending = pool.submit(save_version, store, first)
        try:
            assert paused.wait(5)
            pool.submit(save_version, store, second).result(timeout=5)
        finally:
            resume.set()
        with pytest.raises(OSError, match="lock unavailable") if failure else nullcontext():
            pending.result(timeout=5)
    check_store(store, [second] if failure else [first, second], [first] if failure else [], manifests)


@pytest.mark.parametrize("seed", range(10))
def test_version_save_orders(store, tmp_path, manifests, seed):
    rng = random.Random(seed)
    saved, pending = [], []
    batches = [["p1"], ["p2", "p1"], ["p3", "p2", "p4"]]
    for index in range(50):
        weights = [4, 3, 2 if pending else 0, 1 if saved else 0, 1]
        action = rng.choices(["save", "fail", "retry", "duplicate", "reopen"], weights=weights)[0]
        if action == "reopen":
            store = ModelVersionStore(str(tmp_path / "versions.json"))
        elif action == "duplicate":
            with pytest.raises(ValueError):
                save_version(store, rng.choice(saved))
        elif action == "fail":
            version = prepare_version(tmp_path, index, rng.choice(batches), manifests)
            fail_save(store, version)
            pending.append(version)
        else:
            version = (pending.pop(rng.randrange(len(pending))) if action == "retry"
                       else prepare_version(tmp_path, index, rng.choice(batches), manifests))
            save_version(store, version)
            saved.append(version)
        check_store(store, saved, pending, manifests)
