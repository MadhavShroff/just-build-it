"""No test writes to the real JBI home. The name sorts first: `unittest discover -s tests` loads the modules in
order and does not load the package, so this import must come before each module that imports jbi."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import tests

ROOT = Path(__file__).resolve().parent.parent
PROBE = "import unittest\nfrom jbi import cli\nclass T(unittest.TestCase):\n    def test_home(self):\n        print('HOME=%s' % cli.HOME)\n"


class OwnHomeTest(unittest.TestCase):
    def test_the_home_of_this_process_is_temporary(self):
        from jbi import cli
        self.assertEqual(cli.HOME, Path(tests._home.name))
        self.assertNotEqual(cli.HOME, Path.home() / ".just-build-it")

    def test_this_module_is_the_first_of_the_discovery_order(self):
        self.assertEqual(min(p.name for p in Path(__file__).parent.glob("test*.py")), Path(__file__).name)

    def test_each_runner_replaces_the_home_of_the_caller(self):
        """A caller with no JBI_HOME, and a caller whose JBI_HOME is the real one, both get a temporary home."""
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
                       "by name": ["unittest", "tests.test_probe"]}
            for label, argv in runners.items():
                for real in (None, str(home / ".just-build-it")):
                    with self.subTest(runner=label, jbi_home=real):
                        env = {**base, **({"JBI_HOME": real} if real else {})}
                        done = subprocess.run([sys.executable, "-m", *argv], cwd=copy, env=env, capture_output=True,
                                              text=True, timeout=60)
                        self.assertEqual(done.returncode, 0, done.stderr)
                        self.assertIn("HOME=", done.stdout)
                        self.assertNotIn(str(home), done.stdout)
            self.assertEqual(list(home.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
