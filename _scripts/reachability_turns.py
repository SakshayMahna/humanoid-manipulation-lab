"""Save a chart of how much of the start area the arm can reach, for each cube turn.

Run from the repository root:

    uv run python docs/_scripts/reachability_turns.py
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "pick_place"))
matplotlib.use("Agg")  # draw without a window

import matplotlib.pyplot as plt  # noqa: E402

from env import CUBE_RANGE, CUBE_TURN, PickPlaceEnv  # noqa: E402
from scene import CUBE_XY, TARGET_XY  # noqa: E402
from scripted_policy import PLACE_SHIFT, ScriptedPolicy, waypoints  # noqa: E402

IMAGE = ROOT / "docs/assets/images/week-1/reachability_turns.png"
TURNS = np.arange(-45, 46, 5)  # degrees
SPOTS = 6  # per side of the start area


def reachable_share(policy, qpos, turn):
    """Return the share of start spots the arm can fully follow for this turn."""
    offsets = np.linspace(-CUBE_RANGE, CUBE_RANGE, SPOTS)
    spots = [CUBE_XY + np.array([dx, dy]) for dx in offsets for dy in offsets]
    return np.mean([policy.follow(qpos, waypoints(xy, turn, TARGET_XY + PLACE_SHIFT)) is not None for xy in spots])


def main():
    env = PickPlaceEnv()
    policy = ScriptedPolicy(env.model, env.arm)
    shares = 100 * np.array([reachable_share(policy, env.data.qpos, turn) for turn in TURNS])

    _, axes = plt.subplots(figsize=(8, 4.5))
    axes.axvspan(-CUBE_TURN, CUBE_TURN, color="#dbe9f6", linewidth=0)
    axes.text(0, 50, f"chosen range\n±{CUBE_TURN}°", ha="center", va="center", color="#08306b")
    axes.plot(TURNS, shares, color="#2171b5", linewidth=2, marker="o", markersize=8)
    for turn, share in zip(TURNS, shares, strict=True):
        if turn in (-45, 45) or share < 100 and abs(turn) == 25:
            axes.annotate(f"{share:.0f}%", (turn, share), xytext=(0, -18), textcoords="offset points", ha="center")

    axes.set_title(f"Share of the start area the right arm can fully reach ({SPOTS}×{SPOTS} spots)")
    axes.set(xlabel="cube turn (degrees)", ylabel="reachable (%)", ylim=(0, 105), xticks=TURNS[::2])
    axes.grid(axis="y", color="#e6e6e6")
    axes.spines[["top", "right"]].set_visible(False)
    plt.savefig(IMAGE, dpi=150, bbox_inches="tight")
    print(IMAGE.relative_to(ROOT), dict(zip(TURNS.tolist(), shares.round().astype(int).tolist(), strict=True)))


if __name__ == "__main__":
    main()
