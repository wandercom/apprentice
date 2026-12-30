"""Check registration against independent catalogs of expected colors."""

import random
import unittest

from plugin_registry import DuplicatePluginError, PluginRegistry, UnknownPluginError


class TestFoldCatalog(unittest.TestCase):
    def assert_catalog(self, registry, expected):
        self.assertCountEqual(registry.list_plugins(), expected.keys())
        self.assertEqual(len(registry), len(expected))
        for name, color in expected.items():
            self.assertIn(name, registry)
            self.assertEqual(registry.create(name), color)

    def test_trailing_newline(self):
        registry = PluginRegistry("flat")
        with self.assertRaises(ValueError):
            registry.register("a\n", lambda: "red")
        self.assert_catalog(registry, {})
        self.assertNotIn("a\n", registry)
        with self.assertRaises(UnknownPluginError):
            registry.create("a\n")

    def test_trailing_newline_preserves_entries(self):
        registry = PluginRegistry("flat")
        registry.register("a", lambda: "blue")
        registry.register("b_2", lambda: "green")
        with self.assertRaises(ValueError):
            registry.register("a\n", lambda: "red")
        self.assert_catalog(registry, {"a": "blue", "b_2": "green"})

    def test_isolated_catalogs(self):
        for seed in range(10):
            rng = random.Random(seed)
            catalogs = [(PluginRegistry("flat"), {}), (PluginRegistry("fold"), {})]
            for step in range(50):
                registry, expected = rng.choice(catalogs)
                action = rng.choices(
                    ["register", "duplicate", "noncallable", "unknown", "newline"],
                    weights=[4, 2, 1, 2, 1],
                )[0]
                if action == "duplicate" and not expected:
                    action = "register"

                with self.subTest(seed=seed, step=step, domain=registry.domain, action=action):
                    name = f"shade_{len(expected)}"
                    if action == "register":
                        color = rng.choice(["red", "blue", "green"])
                        registry.register(name, lambda color=color: color)
                        expected[name] = color
                    elif action == "duplicate":
                        name = rng.choice(list(expected))
                        with self.assertRaises(DuplicatePluginError):
                            registry.register(name, lambda: "yellow")
                    elif action == "noncallable":
                        with self.assertRaises(TypeError):
                            registry.register(name, "red")
                    elif action == "unknown":
                        with self.assertRaises(UnknownPluginError) as error:
                            registry.create(name)
                        self.assertCountEqual(error.exception.available, expected.keys())
                    else:
                        with self.assertRaises(ValueError):
                            registry.register(name + "\n", lambda: "red")

                    for catalog, colors in catalogs:
                        self.assert_catalog(catalog, colors)
