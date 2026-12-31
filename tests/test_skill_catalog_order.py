"""Offline catalog assembly and lookup checks."""

import random
import subprocess
import sys
import unittest

import pytest
import yaml

from apprentice.skill_package import SkillPackage, compose_skill_packages, merge_package_data


class TestEventOverlay(unittest.TestCase):
    def test_conflicting_overrides_preserve_base(self):
        crease = {"event_type": "mark", "skill": "fold", "action": "crease"}
        pleat = dict(crease, action="pleat")
        base = {"event_mappings": [crease.copy()]}
        with self.assertRaisesRegex(ValueError, "duplicate event mapping 'mark'"):
            merge_package_data(base, {"event_mappings": [pleat, crease]})
        self.assertEqual(base["event_mappings"], [crease])

    def test_single_override_and_distinct_event(self):
        base = {"event_mappings": [{"event_type": "mark", "skill": "fold", "action": "crease"}]}
        ridge = {"event_type": "ridge", "skill": "fold", "action": "crease"}
        overlay = {"event_mappings": [{"event_type": "mark", "action": "pleat"}, ridge]}
        merged = merge_package_data(base, overlay)
        self.assertEqual(merged["event_mappings"], [dict(ridge, event_type="mark", action="pleat"), ridge])


def package(name, *mappings):
    return SkillPackage(
        package_id=f"paper.{name}",
        skills=[{"name": name, "actions": [{"name": "crease"}, {"name": "pleat"}]}],
        event_mappings=[
            {"event_type": event, "skill": skill, "action": action}
            for event, skill, action in mappings
        ],
    )


@pytest.mark.parametrize("order", ["alone", "first", "last"])
def test_duplicate_event_within_package(order):
    fold = package("fold", ("mark", "fold", "crease"), ("mark", "fold", "pleat"))
    cut = SkillPackage(package_id="paper.cut", skills=[{"name": "cut"}])
    packages = {"alone": [fold], "first": [fold, cut], "last": [cut, fold]}[order]
    with pytest.raises(ValueError, match=r"duplicate event mapping 'mark' in skill package 'paper\.fold'"):
        compose_skill_packages(packages)


def test_package_validate_rejects_duplicate_events(tmp_path):
    path = tmp_path / "fold.yaml"
    fold = package("fold", ("mark", "fold", "crease"), ("mark", "fold", "pleat"))
    path.write_text(yaml.safe_dump(fold.model_dump(exclude_unset=True)), encoding="utf-8")

    # Isolate the CLI's process-wide logging and signal handlers.
    result = subprocess.run(
        [sys.executable, "-c", "from apprentice.cli import main; raise SystemExit(main())",
         "package", "validate", str(path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert "duplicate event mapping 'mark' in skill package 'paper.fold'" in result.stderr


@pytest.mark.parametrize("labels", [("mark", "Mark"), ("é", "e\u0301")])
def test_distinct_events_share_an_action(labels):
    fold = package("fold", *((label, "fold", "crease") for label in labels))
    for packages in ([fold], [fold, package("cut")]):
        catalog = compose_skill_packages(packages)
        for label in labels:
            mapping = catalog.mapping_for_event(label)
            assert (mapping.event_type, mapping.skill, mapping.action) == (label, "fold", "crease")


def test_duplicate_event_without_actions_preserves_package():
    fold = SkillPackage(
        package_id="paper.fold",
        skills=[{"name": "fold"}],
        event_mappings=[{"event_type": "mark", "skill": "fold"} for _ in range(2)],
    )
    before = fold.model_dump()
    with pytest.raises(ValueError, match="duplicate event mapping 'mark'"):
        compose_skill_packages([fold])
    assert fold.model_dump() == before


def assert_catalog(catalog, ledger):
    assert [skill.name for skill in catalog.skills] == list(ledger)
    expected = [
        (event, skill, action)
        for skill, mappings in ledger.items()
        for event, action in mappings
    ]
    assert [(m.event_type, m.skill, m.action) for m in catalog.event_mappings] == expected
    for event, skill, action in expected:
        mapping = catalog.mapping_for_event(event)
        assert (mapping.skill, mapping.action) == (skill, action)
    assert catalog.mapping_for_event("absent") is None


@pytest.mark.parametrize("seed", range(10))
def test_catalog_history(seed):
    rng = random.Random(seed)
    ledger = {"fold": [("mark", "crease"), ("ridge", "pleat")]}
    packages = [package("fold", ("mark", "fold", "crease"), ("ridge", "fold", "pleat"))]
    catalog = compose_skill_packages(packages)
    assert_catalog(catalog, ledger)

    for step in range(50):
        operation = rng.choices(
            ["add", "reverse", "duplicate_event", "duplicate_skill", "unknown_skill", "unknown_action"],
            weights=[4, 2, 3, 2, 1, 1],
        )[0]
        name = f"skill_{step}"
        event = f"event_{step}"
        existing = rng.choice(list(ledger))
        if operation == "add":
            packages.append(package(name, (event, name, "crease")))
            catalog = compose_skill_packages(packages)
            ledger[name] = [(event, "crease")]
        elif operation == "reverse":
            packages.reverse()
            catalog = compose_skill_packages(packages)
            ledger = dict(reversed(list(ledger.items())))
        elif operation == "duplicate_event":
            conflict, _ = rng.choice(ledger[existing])
            candidate = package(name, (conflict, name, "pleat"))
            with pytest.raises(ValueError, match=f"duplicate event mapping '{conflict}'"):
                compose_skill_packages([*packages, candidate])
        elif operation == "duplicate_skill":
            with pytest.raises(ValueError, match=f"duplicate skill '{existing}'"):
                compose_skill_packages([package(existing), *packages])
        elif operation == "unknown_skill":
            with pytest.raises(ValueError, match="references unknown skill 'missing'"):
                package(name, (event, "missing", "crease"))
        else:
            with pytest.raises(ValueError, match="references unknown action 'missing'"):
                package(name, (event, name, "missing"))

        assert_catalog(catalog, ledger)
        assert_catalog(compose_skill_packages(packages), ledger)
