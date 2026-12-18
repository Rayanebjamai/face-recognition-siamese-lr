"""Execute the experiment notebooks in order, in place. Usage: python run_all.py [exp01 ...]"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
for f in sorted((ROOT / "notebooks").glob("exp*.ipynb")):
    if len(sys.argv) > 1 and f.name[:5] not in sys.argv[1:]:
        continue
    t, nb = time.time(), nbformat.read(f, 4)
    print(f"{f.name} ...", flush=True)
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    finally:
        nbformat.write(nb, f)
    print(f"{f.name} done in {(time.time() - t) / 60:.1f} min", flush=True)
