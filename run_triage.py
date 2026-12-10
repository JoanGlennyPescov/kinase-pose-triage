#!/usr/bin/env python3
"""Backwards-compatible entry point.

Kept so existing commands keep working. Prefer the installed console scripts:

    pip install kinase-pose-triage
    kinase-pose-triage poses_pv.sdfgz --residues receptor.txt -o compounds.csv

This shim works from a source checkout without installing anything.
"""

import sys
from pathlib import Path

if __package__ is None and not hasattr(sys, "frozen"):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from kinase_pose_triage.pose_table import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
