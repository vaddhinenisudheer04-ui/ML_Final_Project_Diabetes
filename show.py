r"""Open a milestone notebook, with its saved outputs, as a page in your web browser.

Usage (from the project folder):   .\.venv\Scripts\python show.py 7
Accepts a milestone number (1-7) or a notebook file name. Nothing is re-run.
"""
import os
import sys
import webbrowser
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
OUT_DIR = ROOT / "reports" / "html"


def find_notebook(arg: str) -> Path:
    if arg.isdigit():
        matches = sorted(NB_DIR.glob(f"{int(arg):02d}_*.ipynb"))
    else:
        matches = [NB_DIR / (arg if arg.endswith(".ipynb") else arg + ".ipynb")]
    if not matches or not matches[0].exists():
        sys.exit(f"No notebook found for '{arg}'. Use a number 1-7.")
    return matches[0]


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["1"]:
        nb_path = find_notebook(arg)
        body, _ = HTMLExporter().from_notebook_node(nbformat.read(nb_path, as_version=4))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        html_path = OUT_DIR / (nb_path.stem + ".html")
        html_path.write_text(body, encoding="utf-8")
        print(f"Opening {nb_path.name} in your browser")
        if sys.platform == "win32":
            os.startfile(html_path)
        else:
            webbrowser.open(html_path.as_uri())
