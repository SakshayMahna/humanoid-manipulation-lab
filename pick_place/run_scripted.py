"""Show the scripted pick and place in the viewer."""

import mujoco

from scene import build_model
from scripted_policy import CONTROL_HZ, MOTORS, plan
from view_utils import view


def play(model, data, actions):
    """Open the viewer and send the actions to the motors, holding the last one."""
    motors = [model.actuator(name).id for name in MOTORS]

    def control(model, data):
        step = min(int(data.time * CONTROL_HZ), len(actions) - 1)
        data.ctrl[motors] = actions[step]

    mujoco.set_mjcb_control(control)
    view(model, data)


def main():
    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    play(model, data, plan(model, data))


if __name__ == "__main__":
    main()
