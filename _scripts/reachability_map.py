"""Save the reachability map as an image.

Run from the repository root:

    uv run python docs/_scripts/reachability_map.py
"""

import sys
from pathlib import Path

import matplotlib

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "pick_place"))
matplotlib.use("Agg")  # draw without a window

from reachability import draw, measure  # noqa: E402

IMAGE = ROOT / "docs/assets/images/week-1/reachability_map.png"

if __name__ == "__main__":
    draw(measure()).savefig(IMAGE, dpi=150, bbox_inches="tight")
    print(IMAGE.relative_to(ROOT))
