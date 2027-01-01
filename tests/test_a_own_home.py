"""No test writes to the real JBI home. `unittest discover -s tests` does not load the package, so each test
module that imports jbi or claude_mux_lite must import `tests` before it."""
import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import tests

ROOT = Path(__file__).resolve().parent.parent
PROBE = """import unittest
import tests
from jbi import cli, host_paths
class T(unittest.TestCase):
    def test_home(self):
        print('HOME=%s LEDGER=%s' % (cli.HOME, host_paths.provenance_ledger()))
"""


def _packages(node: ast.AST) -> set[str]:
    names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
    if isinstance(node, ast.ImportFrom) and not node.level:
        names = [node.module]
    return {name.split(".")[0] for name in names}


def unguarded(source: str) -> bool:
    """True when a module imports jbi, also inside a function, with no import of `tests` at its top before that."""
    tree = ast.parse(source)
    product = [n.lineno for n in ast.walk(tree) if _packages(n) & {"jbi", "claude_mux_lite"}]
    guard = [n.lineno for n in tree.body if "tests" in _packages(n)]
    return bool(product) and not (guard and min(guard) < min(product))


class OwnHomeTest(unittest.TestCase):
    def test_the_home_of_this_process_is_temporary(self):
        from jbi import cli
        self.assertEqual(cli.HOME, Path(tests._home.name))
        self.assertNotEqual(cli.HOME, Path.home() / ".just-build-it")

    def test_the_provenance_ledger_of_this_process_is_temporary(self):
        from jbi import host_paths
        self.assertEqual(host_paths.provenance_ledger(), Path(tests._home.name) / "model-provenance.jsonl")

    def test_each_module_that_imports_jbi_imports_tests_first(self):
        modules = sorted(Path(__file__).parent.glob("test*.py"))
        self.assertGreater(len(modules), 100)
        self.assertEqual([m.name for m in modules if unguarded(m.read_text(encoding="utf-8"))], [])

    def test_the_import_check_refuses_each_wrong_form(self):
        for wrong in ("from jbi import cli\n", "import jbi.cli\n", "from claude_mux_lite import sandbox\n",
                      "from jbi import cli\nimport tests\n", "def f():\n    from jbi import cli\n",
                      "def f():\n    import tests\n    from jbi import cli\n"):
            self.assertTrue(unguarded(wrong), wrong)
        for right in ("import tests\nfrom jbi import cli\n", "from tests.test_x import y\nimport jbi\n", "import os\n"):
            self.assertFalse(unguarded(right), right)

    def test_each_runner_replaces_the_home_of_the_caller(self):
        """A caller with no JBI variable, and a caller whose variables name the real files, both get temporary ones."""
        with tempfile.TemporaryDirectory() as tmp:
            copy, home = Path(tmp) / "copy", Path(tmp) / "account"
            (copy / "tests").mkdir(parents=True)
            home.mkdir()
            (copy / "jbi").symlink_to(ROOT / "jbi")
            (copy / "claude_mux_lite").symlink_to(ROOT / "claude_mux_lite")
            for name in ("__init__.py", "conftest.py", "test_a_own_home.py"):
                (copy / "tests" / name).write_bytes((ROOT / "tests" / name).read_bytes())
            (copy / "tests" / "test_probe.py").write_text(PROBE)
            base = {k: v for k, v in os.environ.items() if not k.startswith("JBI_")}
            base.update(HOME=str(home), PYTHONDONTWRITEBYTECODE="1")
            runners = {"discover": ["unittest", "discover", "-s", "tests", "-k", "test_home"],
                       "discover one": ["unittest", "discover", "-s", "tests", "-p", "test_probe.py"],
                       "by name": ["unittest", "tests.test_probe"]}
            for label, argv in runners.items():
                for real in (None, str(home / ".just-build-it")):
                    with self.subTest(runner=label, jbi_home=real):
                        given = {"JBI_HOME": real, "JBI_PROVENANCE_LEDGER": str(home / "ledger.jsonl")} if real else {}
                        env = {**base, **given}
                        done = subprocess.run([sys.executable, "-m", *argv], cwd=copy, env=env, capture_output=True,
                                              text=True, timeout=60)
                        self.assertEqual(done.returncode, 0, done.stderr)
                        self.assertIn("HOME=", done.stdout)
                        self.assertNotIn(str(home), done.stdout)
            self.assertEqual(list(home.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
