"""Replay a saved demo: check that it gives the same run again, then show it in the viewer.

Run from the repository root:

    uv run python pick_place/replay_demo.py 3  # the demo number, 0 by default
"""

import sys

import numpy as np

from env import PickPlaceEnv
from record_demos import FILE
from run_scripted import play


def check(env, demos, index):
    """Run the saved actions from the saved start, and return the largest difference from the saved observations."""
    observation = env.reset(int(demos["seeds"][index]))
    difference = 0.0
    for saved, action in zip(demos["observations"][index], demos["actions"][index], strict=True):
        difference = max(difference, np.abs(observation - saved).max())
        observation = env.step(action)
    return difference, env.success()


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    demos = np.load(FILE)
    env = PickPlaceEnv()

    difference, success = check(env, demos, index)
    print(f"demo {index} (cube {demos['seeds'][index]}): largest difference {difference:.1e}, success {success}")

    env.reset(int(demos["seeds"][index]))
    play(env, demos["actions"][index])


if __name__ == "__main__":
    main()
