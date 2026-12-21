"""The pick and place environment: reset, step and success check."""

import mujoco
import numpy as np

from robot import CONTROL_HZ, RIGHT
from scene import CUBE_REST_HEIGHT, CUBE_XY, TARGET_RADIUS, TARGET_XY, build_model, place_cube, turn_of

CUBE_RANGE = 0.05  # m, each way from CUBE_XY
CUBE_TURN = 20  # degrees, each way, the arm can follow all of these (reachability.py)
REST_TOLERANCE = 0.005  # m


class PickPlaceEnv:
    """One arm, one cube, one target."""

    def __init__(self, arm=RIGHT):
        self.arm = arm
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.motors = [self.model.actuator(name).id for name in arm.motors]
        self.physics_steps = round(1 / CONTROL_HZ / self.model.opt.timestep)

    def reset(self, seed=None):
        """Put the cube at a random place and angle."""
        rng = np.random.default_rng(seed)
        xy = CUBE_XY + rng.uniform(-CUBE_RANGE, CUBE_RANGE, 2)
        turn = rng.uniform(-CUBE_TURN, CUBE_TURN)

        mujoco.mj_resetData(self.model, self.data)
        place_cube(self.data, xy, turn)
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def step(self, action):
        """Apply one action for one control step."""
        self.data.ctrl[self.motors] = action
        mujoco.mj_step(self.model, self.data, self.physics_steps)
        return self.observe()

    def observe(self):
        """Return 16 numbers: 7 arm angles, 2 hand motors, cube position, cube turn (sin, cos), target position."""
        motors = self.data.actuator_length[self.motors]
        cube = self.data.body("cube")
        turn = 4 * np.deg2rad(turn_of(cube))  # times 4: the same after every quarter turn, without a jump
        return np.concatenate([motors, cube.xpos, [np.sin(turn), np.cos(turn)], TARGET_XY])

    def success(self):
        """Is the cube resting on the target, with the hand off it?"""
        position = self.data.body("cube").xpos
        near = np.linalg.norm(position[:2] - TARGET_XY) < TARGET_RADIUS
        resting = abs(position[2] - CUBE_REST_HEIGHT) < REST_TOLERANCE

        cube, table = self.model.geom("cube").id, self.model.geom("table").id
        touching = set()
        for contact in self.data.contact:
            if cube in contact.geom:
                touching.update(contact.geom.tolist())

        return bool(near and resting and touching == {cube, table})
