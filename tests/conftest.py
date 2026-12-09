import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for ch in ("ch01", "ch02", "ch03", "ch04"):
    sys.path.insert(0, str(ROOT / ch))
