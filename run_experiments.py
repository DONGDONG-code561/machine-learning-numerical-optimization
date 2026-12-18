"""Convenient source-tree entry point; also available as `ml-lab` after installation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ml_lab.cli import main

if __name__ == "__main__":
    main()
