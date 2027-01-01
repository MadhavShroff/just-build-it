"""The system atlas (jbi/atlas.py): a stable base map, a DAG overlay that never moves it, a checked script."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import atlas


def _repo(root: Path) -> Path:
    repo = root / "repo"
    files = {
        "tangram-ui/app/(app)/chat/page.tsx": "x", "tangram-ui/lib/api.ts": "x",
        "tangram-backend/nest-backend/src/auth/auth.guard.ts": "x",
        "tangram-backend/nest-backend/src/modules/library/library.service.ts": "x",
        "tangram-backend/nest-backend/src/modules/library/library.entity.ts": "x",
        "tg-contracts/src/workflow/index.ts": "x", "scripts/lib/ci-tier2-paths": "tangram-backend/nest-backend/src/auth\n",
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    for args in (["init", "-q", "-b", "main"], ["add", "-A"],
                 ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    return repo


DAG = {"schemaVersion": 1, "project": "p", "tasks": [
    {"id": "N01-B1", "title": "N01 B1: library export", "deps": [], "acceptance": "true",
     "owns": ["tangram-backend/nest-backend/src/modules/library/library.service.ts",
              "tangram-backend/nest-backend/src/modules/library/library-export.controller.ts",
              "tangram-backend/nest-backend/src/modules/approvals/approval.entity.ts",
              "tg-contracts/src/workflow/approval.contract.ts"], "services": ["mongo"]},
    {"id": "N02-B1", "title": "N02 B1: auth hardening", "deps": [], "acceptance": "true",
     "owns": ["tangram-backend/nest-backend/src/auth/auth.guard.ts", "tangram-ui/lib/__tests__/**"]},
]}


class Atlas(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = _repo(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_base_map_is_deterministic_and_the_overlay_never_moves_it(self):
        a1 = atlas.build_atlas(self.repo, "main")
        a2 = atlas.build_atlas(self.repo, "main")
        self.assertEqual(a1, a2)
        before = json.dumps({k: a1[k] for k in ("systems", "components", "lanes")}, sort_keys=True)
        files, _ = atlas.tree_files(self.repo, "main")
        ov = atlas.overlay(a1, DAG, set(files))
        self.assertEqual(json.dumps({k: a1[k] for k in ("systems", "components", "lanes")}, sort_keys=True), before)
        status = {f["path"].rsplit("/", 1)[-1]: f["status"] for f in ov["files"]}
        self.assertEqual(status["library.service.ts"], "changed")
        self.assertEqual(status["library-export.controller.ts"], "added")
        new = [c["id"] for c in ov["new_components"]]
        self.assertIn("api:modules-approvals", new)              # a new component goes into room to grow
        grow = next(s for s in a1["systems"] if s["id"] == "api")["grow"]
        c = next(c for c in ov["new_components"] if c["id"] == "api:modules-approvals")
        self.assertGreaterEqual(c["y"], grow["y"])
        self.assertTrue(next(f for f in ov["files"] if f["path"].endswith("auth.guard.ts"))["security"])
        self.assertIn("N01", ov["systems"]["mongo"]["nodes"])
        self.assertIn("web:lib", ov["components"])                 # a glob owns entry marks its component

    def test_script_walks_every_level_and_passes_the_check(self):
        base = atlas.build_atlas(self.repo, "main")
        files, _ = atlas.tree_files(self.repo, "main")
        ov = atlas.overlay(base, DAG, set(files))
        dag_text = json.dumps(DAG)
        sc = atlas.compile_script(base, ov, dag_text, "Test wave")
        self.assertEqual(atlas.check_script(sc, base, ov), [])
        levels = {s["level"] for s in sc["scenes"]}
        self.assertEqual(levels, {0, 1, 2, 3})
        self.assertEqual(sc["scenes"][0]["chapter"], "Today")
        self.assertEqual(sc["scenes"][-1]["chapter"], "After")
        bad = json.loads(json.dumps(sc))
        bad["scenes"][1]["camera"] = ["ghost"]
        self.assertTrue(any(p.startswith("A002") for p in atlas.check_script(bad, base, ov)))

    def test_write_atlas_builds_a_player_without_a_voice(self):
        out = Path(self.tmp.name) / "out"
        atlas.write_atlas(out, self.repo, json.dumps(DAG), title="T", ref="main", voice=False)
        for name in ("index.html", "atlas.json", "script.json", "notes.json", "anime.umd.min.js"):
            self.assertTrue((out / name).is_file(), name)
        sc = json.loads((out / "script.json").read_text())
        self.assertIsNone(sc["voice"]["voice"])

    def test_high_level_explainer_ticker_and_voice_speed(self) -> None:
        self.assertAlmostEqual(atlas.TTS_SPEED, 1.34, places=2)
        with tempfile.TemporaryDirectory() as tmp:
            repo = _repo(Path(tmp))
            dag = json.dumps({
                "schemaVersion": 2, "project": "demo", "nodes": [{
                    "id": "N01",
                    "tasks": [{
                        "id": "N01-B1",
                        "title": "N01 B1: Add revision records and mutation controller",
                        "goal": "Persist versioned library heads and expose revision-checked metadata updates.",
                        "invariants": ["Never mutate native source fields through the generic metadata patch."],
                        "owns": [
                            "tangram-backend/nest-backend/src/modules/library/library-version.entity.ts",
                            "tangram-backend/nest-backend/src/modules/library/library.controller.ts",
                            "tangram-backend/nest-backend/src/modules/library/library-version.service.ts",
                        ],
                    }],
                }],
            })
            base = atlas.build_atlas(repo, "HEAD")
            files, _ = atlas.tree_files(repo, "HEAD")
            ov = atlas.overlay(base, json.loads(dag), set(files))
            sc = atlas.compile_script(base, ov, dag, "Demo Wave")
            self.assertEqual(atlas.check_script(sc, base, ov), [])
            for scene in sc["scenes"]:
                self.assertIn("explainer", scene)
                self.assertTrue(scene["explainer"].get("what"))
                self.assertTrue(scene["explainer"].get("data_model"))
                self.assertTrue(scene["explainer"].get("why"))
                self.assertTrue(scene["explainer"].get("impact"))
                self.assertIn("ticker", scene)
                self.assertGreater(len(scene["ticker"]), 0)
                # Spoken narration must explain high-level effect of work, never recite raw .ts/.rs filenames.
                self.assertNotRegex(scene["narration"], r"\b[\w-]+\.(?:ts|tsx|rs|py|json)\b")
            # Optional narratives override replaces narration cleanly.
            sc2 = atlas.compile_script(base, ov, dag, "Demo Wave",
                                       narratives={"S01": {"narration": "Custom architectural overview for the whole platform."}})
            self.assertEqual(sc2["scenes"][0]["narration"], "Custom architectural overview for the whole platform.")


if __name__ == "__main__":
    unittest.main()
