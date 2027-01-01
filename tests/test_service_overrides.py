"""A task gets its own feature flags in the shared services (2026-12-24: 27 browser tasks share one file)."""

from __future__ import annotations

import unittest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import services


def config():
    return services.parse_config({"version": 1, "services": {
        "typst": {"kind": "process", "start": "true", "port": 51053},
        "backend": {"kind": "process", "start": "true", "port": 4517, "env": {"PORT": "4517"}}}})


class ServiceOverrides(unittest.TestCase):
    def test_the_run_default_uses_the_task_node_and_the_task_wins(self):
        shared = {"backend": {"env": {"TG_FEATURES": "{{task.node}}"}}}
        base = config()
        self.assertEqual(dict(services.with_overrides(base, shared, None, node="I02").services["backend"].env),
                         {"PORT": "4517", "TG_FEATURES": "i02"})
        mine = services.with_overrides(base, shared, {"backend": {"env": {"TG_FEATURES": "i04,w03"},
                                                                  "depends_on": ["typst"]}}, node="I04")
        self.assertEqual(dict(mine.services["backend"].env)["TG_FEATURES"], "i04,w03")
        self.assertEqual(mine.order(["backend"]), ["typst", "backend"])
        self.assertEqual(dict(base.services["backend"].env), {"PORT": "4517"})

    def test_bad_overrides_are_refused(self):
        for bad in ({"nope": {"env": {}}}, {"backend": {"start": "rm"}}, {"backend": {"env": {"A": 1}}},
                    {"backend": {"depends_on": ["nope"]}}, {"backend": {"depends_on": ["backend"]}}, []):
            with self.assertRaises(services.ServicesConfigError):
                services.with_overrides(config(), bad)


if __name__ == "__main__":
    unittest.main()
