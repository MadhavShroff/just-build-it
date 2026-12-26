"""Each test process has its own model slots and caps. The real ones belong to the live runs and to the operator."""
import os
import tempfile

_home = tempfile.TemporaryDirectory(prefix="jbi-test-models-")
os.environ["JBI_MODEL_CAPS_FILE"] = os.path.join(_home.name, "model-caps.json")
os.environ["JBI_MODEL_SLOTS_DIR"] = os.path.join(_home.name, "model-slots")
