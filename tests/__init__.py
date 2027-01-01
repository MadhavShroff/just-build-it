"""Each test process has its own JBI home, model slots, caps and provenance ledger. The real ones belong to the live
runs and to the operator. `jbi.cli` reads JBI_HOME one time, at its import, so this must run before a test imports
it: a fixture is too late. pytest and `unittest tests.<module>` load this package first. `unittest discover -s tests`
does not, so each test module that imports jbi imports `tests` before it. test_a_own_home.py checks that."""
import os
import tempfile

_home = tempfile.TemporaryDirectory(prefix="jbi-t-")
os.environ["JBI_HOME"] = _home.name
os.environ["JBI_PROVENANCE_LEDGER"] = os.path.join(_home.name, "model-provenance.jsonl")
os.environ["JBI_SERVICE_STARTS_DIR"] = os.path.join(_home.name, "service-starts")
os.environ["JBI_MODEL_CAPS_FILE"] = os.path.join(_home.name, "model-caps.json")
os.environ["JBI_MODEL_SLOTS_DIR"] = os.path.join(_home.name, "model-slots")
