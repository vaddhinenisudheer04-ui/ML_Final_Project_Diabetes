"""Reproduce every result with one command:   python run_all.py

Executes the seven milestone notebooks in order, in place (outputs saved in the notebooks).
Total run time on a 12-core laptop: about 45 minutes (notebooks 03, 04 and 05 take most of it).
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB_DIR = Path(__file__).resolve().parent / "notebooks"
ORDER = [
    "01_scoping_eda.ipynb",
    "02_data_preparation.ipynb",
    "03_baseline_interpretable_models.ipynb",
    "04_trees_ensembles.ipynb",
    "05_evaluation_model_selection.ipynb",
    "06_complementary_analyses.ipynb",
    "07_interpretation_ethics_deployment.ipynb",
]

if __name__ == "__main__":
    if sys.platform == "win32":   # avoid the zmq/Proactor event-loop warning on Windows
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    for name in (sys.argv[1:] or ORDER):
        t0 = time.time()
        nb = nbformat.read(NB_DIR / name, as_version=4)
        NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}},
                       extra_arguments=["--IPKernelApp.log_level=ERROR"]).execute()  # hide the local-TCP kernel warning
        nbformat.write(nb, NB_DIR / name)
        print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)
