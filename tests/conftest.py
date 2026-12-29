"""Exercise the unpacked skill, including when PYTHONPATH has not been set."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "portrait-fit" / "scripts"))
