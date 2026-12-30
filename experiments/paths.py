"""Resolve paths for the published data or a separate numerical replay."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ISING_DATA", ROOT / "data"))
FIGURES = Path(os.environ.get("ISING_FIGURES", ROOT / "figures"))


def read(folder, name):
    with (folder / name).open(newline="") as f:
        return list(csv.DictReader(f))
