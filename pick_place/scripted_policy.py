"""Scripted pick and place: waypoints for the hand, turned into a list of actions.

The math: inverse kinematics gives the arm angles at each waypoint, q0 and q1. Between
them the arm follows a smooth curve, with t going from 0 to 1 over T seconds:

    q(t) = q0 + b(t) (q1 - q0)        b(t) = 3 t^2 - 2 t^3

b is the only cubic with b(0) = 0, b(1) = 1 and zero speed at both ends. The joints are
fastest halfway, at 1.5 (q1 - q0) / T, so a larger T gives a gentler motion.
"""

import numpy as np

from ik import ArmIK
from robot import CONTROL_HZ, MOTOR_TORQUE
from scene import TABLE_HEIGHT, TARGET_XY

# Height of the grip point above the table, in metres.
HOVER = 0.15
GRASP = 0.025

TILT = 25  # degrees, fingers pointing down
PLACE_SHIFT = np.array([0.015, 0])  # m, the held cube sits this much behind the grip point

# Motor torques: thumb, fingers.
OPEN = [-MOTOR_TORQUE, -MOTOR_TORQUE]
GENTLE = [MOTOR_TORQUE / 3, MOTOR_TORQUE / 3]
CLOSED = [MOTOR_TORQUE, MOTOR_TORQUE]


def waypoints(cube_xy, cube_turn, target_xy):
    """Return the steps of the task: hand position, height, turn, torques and seconds."""
    return [
        (cube_xy, HOVER, cube_turn, OPEN, 1.5),  # move above the cube, in line with its sides
        (cube_xy, GRASP, cube_turn, OPEN, 1.0),  # go down
        (cube_xy, GRASP, cube_turn, GENTLE, 0.6),  # close gently, so the cube is not pushed away
        (cube_xy, GRASP, cube_turn, CLOSED, 0.8),  # squeeze
        (cube_xy, HOVER, cube_turn, CLOSED, 1.0),  # lift
        (target_xy, HOVER, 0, CLOSED, 1.5),  # carry
        (target_xy, GRASP, 0, CLOSED, 1.0),  # go down
        (target_xy, GRASP, 0, OPEN, 0.6),  # let go
        (target_xy, HOVER, 0, OPEN, 1.0),  # move away
    ]


def turn_of(cube):
    """Return how far the cube is turned, in degrees. Every 90 degrees it looks the same."""
    x_axis = cube.xmat.reshape(3, 3)[:, 0]
    turn = np.degrees(np.arctan2(x_axis[1], x_axis[0]))
    return (turn + 45) % 90 - 45


class ScriptedPolicy:
    """Plans the whole pick and place for one arm."""

    def __init__(self, model, arm):
        self.arm = arm
        self.ik = ArmIK(model, arm.joints, arm.grip_site)

    def plan(self, data, target_xy=TARGET_XY):
        """Return the actions for the whole task, one row per control step, or None if out of reach."""
        cube = data.body("cube")
        for part in (1, 0.8, 0.6, 0.4, 0.2, 0):  # turn the hand with the cube, as far as it can reach
            actions = self.follow(data.qpos, waypoints(cube.xpos[:2], part * turn_of(cube), target_xy + PLACE_SHIFT))
            if actions is not None:
                return actions
        return None

    def follow(self, qpos, path):
        """Return the actions that go through the waypoints, or None if one is out of reach."""
        qpos = qpos.copy()
        actions = []
        for (x, y), height, turn, torques, seconds in path:
            start = qpos[self.ik.angles].copy()
            rotation = self.arm.palm_down(TILT, turn * self.arm.mirror)
            goal = self.ik.solve(qpos, np.array([x, y, TABLE_HEIGHT + height]), rotation)
            if goal is None:
                return None

            steps = round(seconds * CONTROL_HZ)
            for t in np.linspace(0, 1, steps + 1)[1:]:
                blend = 3 * t**2 - 2 * t**3
                actions.append([*(start + blend * (goal - start)), *torques])
            qpos[self.ik.angles] = goal
        return np.array(actions)
