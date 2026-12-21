"""Show the scripted pick and place in the viewer."""

import mujoco

from env import PickPlaceEnv
from robot import CONTROL_HZ
from scripted_policy import ScriptedPolicy
from view_utils import view


def play(env, actions):
    """Open the viewer and send the actions to the arm, holding the last one."""

    def control(model, data):
        step = min(int(data.time * CONTROL_HZ), len(actions) - 1)
        data.ctrl[env.motors] = actions[step]

    mujoco.set_mjcb_control(control)
    view(env.model, env.data)


def main():
    env = PickPlaceEnv()
    mujoco.mj_forward(env.model, env.data)  # no reset, so Backspace restarts from the same cube
    play(env, ScriptedPolicy(env.model, env.arm).plan(env.data))


if __name__ == "__main__":
    main()
