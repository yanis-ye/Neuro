"""Rebuild just the optimization tables, plot and test them."""
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    for job in ("search.py", "refine.py", "confirm.py", "guard.py", "plot.py",
                "test_search.py", "test_results.py"):
        subprocess.run([sys.executable, "-B", job], cwd=Path(__file__).parent, check=True)
