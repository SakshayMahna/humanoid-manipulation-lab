"""Record the scripted policy from random starts, and save the runs that worked."""

from pathlib import Path

import numpy as np

from env import PickPlaceEnv
from scripted_policy import ScriptedPolicy

DEMOS = 50
FIRST_SEED = 1000  # seeds below this are kept for testing
FILE = Path(__file__).parent.parent / "data/demos.npz"


def record_episode(env, policy, seed):
    """Return the observations, actions and simulator states of one run, or None if it failed."""
    observation = env.reset(seed)
    actions = policy.plan(env.data)
    if actions is None:
        return None  # out of reach

    observations, states = [], []
    for action in actions:
        observations.append(observation)  # what the robot sees before it acts
        states.append(np.concatenate([env.data.qpos, env.data.qvel]))
        observation = env.step(action)
    return (observations, actions, states) if env.success() else None


def main():
    env = PickPlaceEnv()
    policy = ScriptedPolicy(env.model, env.arm)

    demos, seeds, seed = [], [], FIRST_SEED
    while len(demos) < DEMOS:
        demo = record_episode(env, policy, seed)
        if demo is not None:
            demos.append(demo)
            seeds.append(seed)
        seed += 1

    observations, actions, states = (np.array(part) for part in zip(*demos, strict=True))
    FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(FILE, observations=observations, actions=actions, states=states, seeds=seeds)
    print(f"{len(demos)} demos from {seed - FIRST_SEED} runs, saved to {FILE}")
    print("observations", observations.shape, "actions", actions.shape, "states", states.shape)


if __name__ == "__main__":
    main()
