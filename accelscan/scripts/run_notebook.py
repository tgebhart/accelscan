"""Execute notebooks in place with the project root as the working directory (the notebooks use
root-relative paths like `output/...` and `paper/tables/...`; `jupyter nbconvert --execute` would
run them from `notebooks/`).

    python -m accelscan.scripts.run_notebook notebooks/ai_share.ipynb [more.ipynb ...]
"""
import sys
import time

import nbformat
from nbclient import NotebookClient


def main() -> None:
    for path in sys.argv[1:]:
        t0 = time.time()
        nb = nbformat.read(path, 4)
        try:
            NotebookClient(nb, timeout=None, kernel_name='python3',
                           resources={'metadata': {'path': '.'}}).execute()
        finally:
            nbformat.write(nb, path)   # keep outputs up to a failing cell, for debugging
        print(f'executed {path} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
