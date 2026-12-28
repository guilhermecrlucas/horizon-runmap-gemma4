"""Use one snapshot even if setup activates another while the program runs."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

home = Path(os.environ["HR"])
app = home / os.environ["HR_APP"]
base = app / "bin"
try:
    receipt = json.loads((app / "receipt.json").read_bytes())
    if (Path(sys.prefix) != home / os.environ["HR_ENV"] or len(receipt["sizes"]) != 34
            or receipt["venv"] != os.environ["HR_ENV"]
            or receipt["manifest"] != hashlib.sha256((base / "build-manifest.json").read_bytes()).hexdigest()
            or any((base / name).stat().st_size != size for name, size in receipt["sizes"].items())):
        raise ValueError("Local installation changed")
except (OSError, KeyError, ValueError) as error:
    sys.exit(f"Run .\\setup.cmd to repair this installation. {error}")
os.environ.update(HORIZON_BIN=str(base), HORIZON_CACHE=str(home / "data"))
sys.path.insert(0, str(app))
runpy.run_module("horizon_gemma4", run_name="__main__", alter_sys=True)
