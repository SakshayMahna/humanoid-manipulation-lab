"""The pick and place environment: reset, step and success check."""

import mujoco
import numpy as np

from robot import CONTROL_HZ, RIGHT
from scene import CUBE_SIZE, CUBE_XY, TABLE_HEIGHT, TARGET_XY, build_model

CUBE_RANGE = 0.05  # m, each way from CUBE_XY
CUBE_TURN = np.pi / 4  # rad, each way
TARGET_RADIUS = 0.05  # m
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
        x, y = CUBE_XY + rng.uniform(-CUBE_RANGE, CUBE_RANGE, 2)
        turn = rng.uniform(-CUBE_TURN, CUBE_TURN)

        mujoco.mj_resetData(self.model, self.data)
        cube = self.data.joint("cube")
        cube.qpos[:2] = x, y
        cube.qpos[3:] = np.cos(turn / 2), 0, 0, np.sin(turn / 2)  # quaternion, turned about z
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def step(self, action):
        """Apply one action for one control step."""
        self.data.ctrl[self.motors] = action
        mujoco.mj_step(self.model, self.data, self.physics_steps)
        return self.observe()

    def observe(self):
        """Return 14 numbers: 7 arm angles, 2 hand motors, cube position, target position."""
        motors = self.data.actuator_length[self.motors]
        return np.concatenate([motors, self.data.body("cube").xpos, TARGET_XY])

    def success(self):
        """Is the cube resting on the target, with the hand off it?"""
        position = self.data.body("cube").xpos
        near = np.linalg.norm(position[:2] - TARGET_XY) < TARGET_RADIUS
        resting = abs(position[2] - (TABLE_HEIGHT + CUBE_SIZE / 2)) < REST_TOLERANCE

        cube, table = self.model.geom("cube").id, self.model.geom("table").id
        touching = set()
        for contact in self.data.contact:
            if cube in contact.geom:
                touching.update(contact.geom.tolist())

        return bool(near and resting and touching == {cube, table})
