"""Map how far the hand can turn at each spot on the table, and still pick and place the cube."""

import matplotlib.pyplot as plt
import numpy as np

from env import CUBE_RANGE, PickPlaceEnv
from scene import CUBE_XY, TARGET_RADIUS, TARGET_XY
from scripted_policy import PLACE_SHIFT, ScriptedPolicy, waypoints

STEP = 0.02  # m, between spots
FORWARD = np.arange(0.22, 0.45, STEP)  # x
LEFT = np.arange(-0.42, 0.03, STEP)  # y
TURNS = (-45, -30, -15, 0, 15, 30, 45)  # degrees


def reachable_turns(policy, qpos, xy):
    """Count the cube turns the arm can fully follow from this spot."""
    paths = [waypoints(xy, turn, TARGET_XY + PLACE_SHIFT) for turn in TURNS]
    return sum(policy.follow(qpos, path) is not None for path in paths)


def draw(counts):
    """Draw the map as the robot sees it: forward is up, left is left."""
    figure, axes = plt.subplots(figsize=(10, 6))
    axes.pcolormesh(LEFT, FORWARD, counts, cmap="Blues", vmin=0, vmax=len(TURNS), edgecolor="white", linewidth=2)
    for (row, column), count in np.ndenumerate(counts):
        color = "white" if count > 4 else "black"
        axes.text(LEFT[column], FORWARD[row], count, color=color, ha="center", va="center")

    corner = [CUBE_XY[1] - CUBE_RANGE, CUBE_XY[0] - CUBE_RANGE]
    outline = {"fill": False, "linewidth": 2.5}
    axes.add_patch(plt.Rectangle(corner, 2 * CUBE_RANGE, 2 * CUBE_RANGE, label="cube starts here", **outline))
    axes.add_patch(plt.Circle(TARGET_XY[::-1], TARGET_RADIUS, label="target", linestyle="--", **outline))

    axes.set_title(f"How many of {len(TURNS)} cube turns the right arm can fully follow", pad=30)
    axes.set(xlabel="y (m), the robot's left is positive", ylabel="x (m), forward", aspect="equal")
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    axes.invert_xaxis()
    axes.spines[:].set_visible(False)
    return figure


def measure():
    """Return the count for every spot, one row per distance forward."""
    env = PickPlaceEnv()
    policy = ScriptedPolicy(env.model, env.arm)
    return np.array([[reachable_turns(policy, env.data.qpos, (x, y)) for y in LEFT] for x in FORWARD])


def main():
    draw(measure())
    plt.show()


if __name__ == "__main__":
    main()
