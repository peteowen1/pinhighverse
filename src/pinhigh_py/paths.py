"""Portable path resolver for pinhighverse."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "pinhighdata"
