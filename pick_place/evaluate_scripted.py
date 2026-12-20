"""Measure how often the scripted policy succeeds from random starts."""

from env import PickPlaceEnv
from scripted_policy import ScriptedPolicy

EPISODES = 50


def run_episode(env, policy, seed):
    """Run one pick and place, and return whether it worked."""
    env.reset(seed)
    actions = policy.plan(env.data)
    if actions is None:
        return False  # out of reach
    for action in actions:
        env.step(action)
    return env.success()


def main():
    env = PickPlaceEnv()
    policy = ScriptedPolicy(env.model, env.arm)
    failed = [seed for seed in range(EPISODES) if not run_episode(env, policy, seed)]
    print(f"{EPISODES - len(failed)} / {EPISODES} succeeded, failed seeds: {failed}")


if __name__ == "__main__":
    main()
