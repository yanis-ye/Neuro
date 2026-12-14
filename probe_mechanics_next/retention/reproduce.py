"""Rebuild, then verify every part of the purely computational study."""
from pathlib import Path
import subprocess
import sys


def main():
    folder = Path(__file__).parent
    for args in (["guide.py"], ["run.py"], ["verify.py"], ["figures.py"],
                 ["-m", "unittest", "discover", "-v"], ["bench/test_analysis.py", "-v"]):
        subprocess.run([sys.executable, "-B", *args], cwd=folder, check=True)


if __name__ == "__main__":
    main()
