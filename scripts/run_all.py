"""
Convenience wrapper: train then evaluate in one command.

Usage:
    python scripts/run_all.py
"""

import subprocess
import sys
import os

scripts_dir = os.path.dirname(os.path.abspath(__file__))


def run(script):
    print(f"\n{'='*60}")
    print(f"Running: {script}")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, os.path.join(scripts_dir, script)],
        cwd=os.path.dirname(scripts_dir),
    )
    if result.returncode != 0:
        print(f"ERROR: {script} failed with return code {result.returncode}")
        sys.exit(result.returncode)


if __name__ == "__main__":
    run("train.py")
    run("evaluate.py")
    print("\nDone! Check the ./results/ directory for outputs.")
