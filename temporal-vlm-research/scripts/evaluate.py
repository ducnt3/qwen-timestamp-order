"""Shim for `research-lab evaluate`; all logic lives in research_lab.cli."""

import sys

from research_lab.cli import app

if __name__ == "__main__":
    sys.argv[1:1] = ["evaluate"]
    app()
