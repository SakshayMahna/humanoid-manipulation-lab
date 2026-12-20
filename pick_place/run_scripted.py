"""Show the scripted pick and place in the viewer."""

import mujoco

from robot import CONTROL_HZ, RIGHT
from scene import build_model
from scripted_policy import ScriptedPolicy
from view_utils import view


def play(model, data, arm, actions):
    """Open the viewer and send the actions to one arm, holding the last one."""
    motors = [model.actuator(name).id for name in arm.motors]

    def control(model, data):
        step = min(int(data.time * CONTROL_HZ), len(actions) - 1)
        data.ctrl[motors] = actions[step]

    mujoco.set_mjcb_control(control)
    view(model, data)


def main():
    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    play(model, data, RIGHT, ScriptedPolicy(model, RIGHT).plan(data))


if __name__ == "__main__":
    main()
