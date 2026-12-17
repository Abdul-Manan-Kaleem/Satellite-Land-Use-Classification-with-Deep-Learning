"""Execute the capstone notebook end-to-end (live training) and save it with outputs."""
import sys, nbformat
from pathlib import Path
from nbclient import NotebookClient
nbp = Path(sys.argv[1]).resolve()
nb = nbformat.read(nbp, 4)
try:
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(nbp.parent)}}).execute()
except Exception:
    nbformat.write(nb, nbp.with_name(nbp.stem + "_FAILED.ipynb"))   # keep partial outputs for debugging
    raise
nbformat.write(nb, nbp)
print("executed ->", nbp)
