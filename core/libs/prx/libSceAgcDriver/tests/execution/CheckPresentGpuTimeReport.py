import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


executable = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as directory:
    copy = Path(shutil.copy2(executable, directory))
    environment = {name: value for name, value in os.environ.items() if name != "APS5_NO_HOST_IMPORT"}
    result = subprocess.run([str(copy)], env=environment)
    if result.returncode:
        sys.exit(result.returncode)
    run = json.loads((copy.parent / "anyps5-report.json").read_text(encoding="utf-8"))["run"]

times = run["gpuBusyMs"]
if times is None or not 0 < times["p50"] <= times["p90"] <= times["p99"]:
    sys.exit(f"the report of a run that presents with batch timestamps has no GPU times: {run}")
