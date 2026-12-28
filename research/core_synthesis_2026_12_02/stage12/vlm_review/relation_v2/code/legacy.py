"""Use unchanged, pinned REL1 modules from the sibling directory or a flat export."""
import sys
from pathlib import Path

old = Path(__file__).resolve().parents[2] / "relation_v1" / "code"
if old.is_dir():
    sys.path.insert(0, str(old))
from protocol import (boxes_ok, digest, load, pick, predictions, require, supply, write)
from metrics import events, score, band
