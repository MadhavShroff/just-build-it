"""dag-lint content checks. Each arm proves a finding fires on its own subject and stays quiet when the
subject is legal, so a check that reads nothing cannot pass."""
import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.dag_lint import Tree, acceptance_paths, lint_tasks

FILES = ["src/a.ts", "src/b.ts", "app/x/__tests__/a.spec.ts", "scripts/check.sh"]


def task(tid, deps=(), owns=(), acceptance="true", creates=()):
    return {"id": tid, "deps": list(deps), "owns": list(owns), "acceptance": acceptance, "creates": list(creates)}


def codes(tasks):
    return sorted((f.code, f.task, f.path) for f in lint_tasks(tasks, Tree.from_files(FILES)))


class OwnsMissing(unittest.TestCase):
    def test_L001_absent_owned_path_is_a_finding(self):
        self.assertEqual(codes([task("T1", owns=["src/typo.ts"])]), [("L001", "T1", "src/typo.ts")])

    def test_L001_existing_path_glob_and_directory_are_clean(self):
        self.assertEqual(codes([task("T1", owns=["src/a.ts", "src/**", "app/x"])]), [])

    def test_L001_creates_declares_a_new_file(self):
        self.assertEqual(codes([task("T1", owns=["src/new.ts"], creates=["src/new.ts"])]), [])

    def test_L001_ancestor_owner_makes_the_path_legal(self):
        tasks = [task("T1", owns=["src/new.ts"], creates=["src/new.ts"]),
                 task("T2", deps=["T1"], owns=["src/new.ts"])]
        self.assertEqual(codes(tasks), [])

    def test_L001_a_sibling_owner_does_not_make_the_path_legal(self):
        tasks = [task("T1", owns=["src/new.ts"], creates=["src/new.ts"]), task("T2", owns=["src/new.ts"])]
        self.assertIn(("L001", "T2", "src/new.ts"), codes(tasks))


class OwnsUnordered(unittest.TestCase):
    def test_L002_overlap_without_deps_is_a_finding(self):
        tasks = [task("T1", owns=["src/a.ts"]), task("T2", owns=["src/**"])]
        self.assertEqual(codes(tasks), [("L002", "T1", "T2")])

    def test_L002_transitive_deps_order_the_pair(self):
        tasks = [task("T1", owns=["src/a.ts"]), task("T2", deps=["T1"], owns=["src/b.ts"]),
                 task("T3", deps=["T2"], owns=["src/a.ts"])]
        self.assertEqual(codes(tasks), [])

    def test_L002_disjoint_owns_are_clean(self):
        self.assertEqual(codes([task("T1", owns=["src/a.ts"]), task("T2", owns=["src/b.ts"])]), [])


class AcceptancePath(unittest.TestCase):
    def test_L003_missing_test_file_is_a_finding(self):
        acc = "bash scripts/check.sh && node scripts/missing.mjs"
        self.assertEqual(codes([task("T1", acceptance=acc)]), [("L003", "T1", "scripts/missing.mjs")])

    def test_L003_cwd_prefix_resolves_relative_paths(self):
        acc = "yarn --cwd app jest x/__tests__/a.spec.ts"
        self.assertEqual(codes([task("T1", acceptance=acc)]), [])

    def test_L003_a_path_the_task_owns_may_be_new(self):
        acc = "jest app/x/__tests__/new.spec.ts"
        self.assertEqual(codes([task("T1", acceptance=acc, owns=["app/x/__tests__/new.spec.ts"],
                                     creates=["app/x/__tests__/new.spec.ts"])]), [])

    def test_acceptance_paths_skips_flags_urls_and_globs(self):
        self.assertEqual(acceptance_paths("jest --config=a/b.json http://x/y.js 'src/*.ts' -t name src/c.ts"),
                         ["a/b.json", "src/c.ts"])


class GitTree(unittest.TestCase):
    def test_tree_reads_paths_at_the_named_commit_only(self):
        with tempfile.TemporaryDirectory() as d:
            run = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)
            run("init", "-q")
            Path(d, "src").mkdir()
            Path(d, "src/old.ts").write_text("x")
            run("add", ".")
            run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "1")
            Path(d, "src/later.ts").write_text("y")   # in the worktree, not in the commit
            tree = Tree(Path(d), "HEAD")
            self.assertTrue(tree.exists("src/old.ts") and tree.exists("src"))
            self.assertFalse(tree.exists("src/later.ts"))


if __name__ == "__main__":
    unittest.main()


class DescriptorFile(unittest.TestCase):
    def behaviour(self, file):
        return {"id": "N01-B01", "tests": [{"file": file}]}

    def test_L004_a_descriptor_file_outside_read_only_is_a_finding(self):
        t = {**task("T1"), "behaviours": [self.behaviour("app/x/__tests__/new.spec.ts")]}
        self.assertEqual(codes([t]), [("L004", "T1", "app/x/__tests__/new.spec.ts")])

    def test_L004_and_L003_accept_a_read_only_descriptor_file(self):
        f = "app/x/__tests__/new.spec.ts"
        t = {**task("T1", acceptance=f"jest {f}"), "behaviours": [self.behaviour(f)], "read_only": [f]}
        self.assertEqual(codes([t]), [])


class OwnsElsewhere(unittest.TestCase):
    TREE = ["deep/scripts/census.mjs", "test/a01/helpers/harness.ts"]

    def found(self, owns, **extra):
        t = {**task("T1", owns=[owns]), **extra}
        return [(f.code, f.path) for f in lint_tasks([t], Tree.from_files(self.TREE))]

    def test_L005_a_path_that_lost_a_leading_directory_is_a_finding(self):
        self.assertEqual(self.found("scripts/census.mjs"), [("L005", "scripts/census.mjs")])

    def test_L005_fires_even_when_the_task_says_it_creates_the_file(self):
        self.assertEqual(self.found("scripts/census.mjs", creates=["scripts/census.mjs"]),
                         [("L005", "scripts/census.mjs")])

    def test_L005_clears_only_when_the_task_names_the_existing_file_it_is_not(self):
        # Verifier finding F3: a real new file at a path whose deeper twin exists had no way to clear
        # L005. `creates` alone still does not clear it (R01-B4a); distinct_from must name the twin.
        self.assertEqual(self.found("scripts/census.mjs", creates=["scripts/census.mjs"],
                                    distinct_from={"scripts/census.mjs": "deep/scripts/census.mjs"}), [])
        self.assertEqual(self.found("scripts/census.mjs", creates=["scripts/census.mjs"],
                                    distinct_from={"scripts/census.mjs": "other/scripts/census.mjs"}),
                         [("L005", "scripts/census.mjs")])

    def test_distinct_from_reaches_the_flat_task(self):
        # Verifier finding M2: no test reddened when flatten dropped distinct_from.
        import json as _json
        from jbi import dag_v2
        doc = _json.loads((Path(__file__).parent / "fixtures" / "dag_v2_valid.json").read_text())
        own = doc["nodes"][0]["tasks"][0]["owns"][0]
        own["distinct_from"] = "deep/" + own["path"]
        flat = dag_v2.load(doc)[0]
        self.assertEqual(flat["distinct_from"], {own["path"]: "deep/" + own["path"]})

    def test_L006_a_new_file_with_a_common_name_is_a_same_name_finding(self):
        self.assertEqual(self.found("test/w04/helpers/harness.ts"), [("L006", "test/w04/helpers/harness.ts")])

    def test_L006_is_quiet_when_the_task_declares_the_new_file(self):
        self.assertEqual(self.found("test/w04/helpers/harness.ts", creates=["test/w04/helpers/harness.ts"]), [])

    def test_severity_v1_errors_only_on_L005_v2_on_every_rule_but_L002(self):
        from jbi.dag_lint import ERROR, WARNING, Finding, severity
        f = lambda code: Finding(code, "T1", "m")
        self.assertEqual([severity(f(c), 1) for c in ("L001", "L002", "L005", "L006")],
                         [WARNING, WARNING, ERROR, WARNING])
        self.assertEqual([severity(f(c), 2) for c in ("L001", "L002", "L005", "L006")],
                         [ERROR, WARNING, ERROR, ERROR])


def test_l002_blocks_same_wave_overlap_and_l038_flags_oversized_task():
    import contextlib
    import io
    import json
    import os
    from jbi import cli, dag_lint, dag_loader, protocol, tracking
    from jbi.engine import Engine
    from jbi.protocol import ProtocolError
    from jbi.store import Store, now

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)
        git("init", "-q", "-b", "main")
        files = {
            "src/shared.ts": "export const x = 1;\n",
            "src/additive.ts": "export const reg = [];\n",
            "src/other.ts": "export const y = 2;\n",
            "src/god.ts": "".join(f"export const line_{i} = {i};\n" for i in range(4005)),
            "src/__tests__/god.spec.ts": (
                "import { readFileSync } from 'fs';\n"
                "const src = readFileSync('src/god.ts', 'utf8');\n"
                "const lineCount = src.split('\\n').length;\n"
                "expect(lineCount).toBeLessThanOrEqual(4005);\n"
            ),
            ".jbi/additive-paths.json": json.dumps({"version": 1, "paths": ["src/additive.ts"]}),
            "sub1/a.ts": "1\n", "sub2/b.ts": "2\n", "sub3/c.ts": "3\n",
            "sub4/d.ts": "4\n", "sub5/e.ts": "5\n",
        }
        for rel, body in files.items():
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")
        git("add", ".")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
        base = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()

        def mk_task(tid, owns, deps=(), **extra):
            return {
                "id": tid,
                "title": tid,
                "goal": "Implement the task cleanly with full coverage.",
                "deps": list(deps),
                "owns": list(owns),
                "acceptance": "echo ok",
                "contracts": ["Port"],
                **extra,
            }

        def mk_dag(tasks_list):
            return {
                "schemaVersion": 1, "project": "p", "repo": str(repo), "base": base,
                "mode": "existing", "waves": "auto", "tasks": tasks_list,
                "features": [{"id": "F1", "title": "f", "tasks": [t["id"] for t in tasks_list],
                              "e2e_acceptance": "echo ok", "test_surface": "/"}],
            }

        def run_cli(dag_doc, *flags):
            p = root / "dag.json"
            p.write_text(json.dumps(dag_doc), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = dag_lint.main([str(p), *flags])
            return rc, buf.getvalue()

        # 1. Same-wave overlap: ERROR in new mode, WARNING in resume mode.
        overlap_tasks = [mk_task("T1", ["src/shared.ts"]), mk_task("T2", ["src/shared.ts"])]
        errs_new, warns_new = dag_lint.check(overlap_tasks, repo=repo, base=base, version=1, new_plan=True)
        assert [f.code for f in errs_new] == ["L002"]
        assert warns_new == []
        errs_res, warns_res = dag_lint.check(overlap_tasks, repo=repo, base=base, version=1, new_plan=False)
        assert errs_res == []
        assert [f.code for f in warns_res] == ["L002"]

        rc_new, out_new = run_cli(mk_dag(overlap_tasks))
        assert rc_new == 1 and "ERROR L002 T1 [T2]" in out_new
        rc_res, out_res = run_cli(mk_dag(overlap_tasks), "--resume")
        assert rc_res == 1 and "WARNING L002 T1 [T2]" in out_res and "ERROR " not in out_res

        try:
            dag_loader.refuse_lint_errors(dag_loader.load_document(json.dumps(mk_dag(overlap_tasks))))
            raise AssertionError("expected L002 refusal on new DAG load")
        except dag_loader.Invalid as exc:
            assert "L002" in str(exc)

        # Escapes for L002: dep edge, additive path, allow_conflict_reason.
        assert dag_loader.refuse_lint_errors(dag_loader.load_document(json.dumps(
            mk_dag([mk_task("T1", ["src/shared.ts"]), mk_task("T2", ["src/shared.ts"], deps=["T1"])])
        ))) == []
        assert dag_loader.refuse_lint_errors(dag_loader.load_document(json.dumps(
            mk_dag([mk_task("T1", ["src/additive.ts"]), mk_task("T2", ["src/additive.ts"])])
        ))) == []
        assert dag_loader.refuse_lint_errors(dag_loader.load_document(json.dumps(
            mk_dag([mk_task("T1", ["src/shared.ts"]),
                    mk_task("T2", ["src/shared.ts"], allow_conflict_reason="Disjoint exports.")])
        ))) == []
        try:
            dag_loader.refuse_lint_errors(dag_loader.load_document(json.dumps(
                mk_dag([mk_task("T1", ["src/shared.ts"]),
                        mk_task("T2", ["src/shared.ts"], allow_conflict_reason="   ")])
            )))
            raise AssertionError("whitespace allow_conflict_reason must not clear L002")
        except dag_loader.Invalid as exc:
            assert "L002" in str(exc)

        # 2. D06-B4h shape: backend + ui + 4 more services + pinned >4,000-line god file, no split_plan.
        d06_like = mk_task(
            "D06-B4h",
            ["src/god.ts"],
            services=["backend", "ui", "mongo", "redis", "typst", "minio"],
        )
        errs_d06, _ = dag_lint.check([d06_like], repo=repo, base=base, version=1, new_plan=True)
        assert [f.code for f in errs_d06] == ["L038", "L038"]
        assert any("other services" in f.message for f in errs_d06)
        assert any("src/god.ts" in f.path and "split_plan" in f.message for f in errs_d06)

        # Only size_reason leaves the pinned god file error; only split_plan leaves the services error.
        errs_only_size, _ = dag_lint.check(
            [{**d06_like, "size_reason": "Full stack browser journey."}],
            repo=repo, base=base, version=1, new_plan=True,
        )
        assert [(f.code, f.path) for f in errs_only_size] == [("L038", "src/god.ts")]
        errs_only_split, _ = dag_lint.check(
            [{**d06_like, "split_plan": "Move new helpers to src/god.part.ts."}],
            repo=repo, base=base, version=1, new_plan=True,
        )
        assert [(f.code, f.path) for f in errs_only_split] == [("L038", "")]

        # With both size_reason and split_plan, D06-B4h shape passes cleanly.
        d06_ok = {
            **d06_like,
            "size_reason": "Full stack browser journey.",
            "split_plan": "Move new helpers to src/god.part.ts.",
        }
        assert dag_loader.refuse_lint_errors(dag_loader.load_document(json.dumps(mk_dag([d06_ok])))) == []

        # ui-prod triggers L038 with >2 extra services; 2 extra services is allowed.
        ui_prod_big = mk_task("U1", ["src/other.ts"], services=["backend", "ui-prod", "mongo", "redis", "typst"])
        ui_prod_ok = mk_task("U2", ["src/other.ts"], services=["backend", "ui-prod", "mongo", "redis"])
        assert [f.code for f in dag_lint.task_oversized_risk([ui_prod_big])] == ["L038"]
        assert dag_lint.task_oversized_risk([ui_prod_ok]) == []

        # Clause (b): >4 top-level subsystems triggers L038; size_reason clears it.
        five_sub = mk_task("SUB5", ["sub1/a.ts", "sub2/b.ts", "sub3/c.ts", "sub4/d.ts", "sub5/e.ts"])
        assert [f.code for f in dag_lint.task_oversized_risk([five_sub])] == ["L038"]
        assert dag_lint.task_oversized_risk([{**five_sub, "size_reason": "Cross-cut rename."}]) == []

        # Resume mode never runs L038 and keeps L002 as warning on stored plans.
        rc_d06_res, out_d06_res = run_cli(mk_dag([d06_like]), "--resume")
        assert rc_d06_res == 0 and "dag-lint: clean" in out_d06_res

        # 3. Engine _task_add enforces both L002 and L038, and stored plan resume stays clean.
        state = protocol.initial_state("r-test", now(), name="demo", mode="existing", target=str(repo),
                                       max_sessions=2, lanes=1, tmux="")
        state["run"]["phase"] = "execute"
        state["bootstrap"]["base_branch"] = "main"
        state["plan"] = {
            "revision": 1,
            "order": ["T1", "D06-OLD"],
            "waves": [["T1", "D06-OLD"]],
            "tasks": {
                "T1": {**mk_task("T1", ["src/shared.ts"]), "status": "ready", "wave": 1},
                "D06-OLD": {**d06_like, "id": "D06-OLD", "owns": ["src/shared.ts", "src/god.ts"],
                            "status": "ready", "wave": 1},
            },
        }
        store = Store(root / "run.db", state)
        try:
            res_errs, res_warns = cli._lint_open_tasks(store)
            assert res_errs == []
            assert [f.code for f in res_warns] == ["L002"]

            engine = Engine(store, completer=None, runtime=None)
            try:
                engine._task_add("task.add", {"spec": mk_task("ADD-L002", ["src/shared.ts"]), "reason": "add"})
                raise AssertionError("expected L002 refusal in task.add")
            except ProtocolError as exc:
                assert exc.code == "payload_invalid" and "L002" in exc.message

            try:
                engine._task_add("task.add", {"spec": d06_like, "reason": "add"})
                raise AssertionError("expected L038 refusal in task.add")
            except ProtocolError as exc:
                assert exc.code == "payload_invalid" and "L038" in exc.message

            engine._task_add("task.add", {
                "spec": {**d06_ok, "id": "D06-ADD", "owns": ["src/god.ts"],
                         "allow_conflict_reason": "Touches new companion file only."},
                "reason": "approved split",
            })
            assert store.read("/plan/tasks/D06-ADD/split_plan") == d06_ok["split_plan"]
            assert store.read("/plan/tasks/D06-ADD/allow_conflict_reason") == "Touches new companion file only."
        finally:
            store.close()

        # 4. Cross-run mode (--against-active-runs) reads live leases read-only via peer_coordination.
        runs_root = root / "runs"
        live_dir = runs_root / "r-live"
        live_dir.mkdir(parents=True)
        (live_dir / "control.json").write_text(json.dumps({"pid": os.getpid(), "run_id": "r-live"}), encoding="utf-8")
        live_state = protocol.initial_state("r-live", now(), name="live", mode="existing", target=str(repo),
                                            max_sessions=1, lanes=1, tmux="")
        live_state["plan"] = {
            "revision": 1, "order": ["LIVE-1"], "waves": [["LIVE-1"]],
            "tasks": {"LIVE-1": {**mk_task("LIVE-1", ["src/shared.ts", "src/additive.ts"]),
                                 "status": "implement", "wave": 1}},
        }
        Store(live_dir / "run.db", live_state).close()
        tr = tracking.Tracking(live_dir / "fleet.db")
        tr.create_task(title="LIVE-1", owns=["src/shared.ts", "src/additive.ts"], branch="jbi/LIVE-1",
                       worktree=repo, base_commit=base, task_id="LIVE-1")
        tr.dispatch("LIVE-1", session_id="s-1", owns=["src/shared.ts", "src/additive.ts"], branch="jbi/LIVE-1",
                    worktree=repo, continuation=False)
        tr.close()

        cross_dag = mk_dag([mk_task("NEW-1", ["src/shared.ts"]), mk_task("NEW-2", ["src/additive.ts"])])
        rc_cross, out_cross = run_cli(cross_dag, "--against-active-runs", "--runs-root", str(runs_root))
        assert rc_cross == 1
        assert "ERROR L002 NEW-1 [r-live/LIVE-1]" in out_cross
        assert "NEW-2" not in out_cross

        cross_escaped = mk_dag([
            mk_task("NEW-1", ["src/shared.ts"], allow_conflict_reason="Serialized manually."),
            mk_task("NEW-2", ["src/additive.ts"]),
        ])
        rc_esc, out_esc = run_cli(cross_escaped, "--against-active-runs", "--runs-root", str(runs_root))
        assert rc_esc == 0 and "dag-lint: clean" in out_esc

        parsed_alias = cli.parse_args(["lint", "--against-active-runs", "x.json"])
        assert parsed_alias.command == "lint" and parsed_alias.against_active_runs is True
