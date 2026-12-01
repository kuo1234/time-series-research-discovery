import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(HERE))
# main's i96 code (kuo: ~/i96_r1/code_v5).  Override with I98_CORE_DIR.
os.environ.setdefault("I98_CORE_DIR", str(Path.home() / "i96_r1" / "code_v5"))
