"""Scripted pick and place: waypoints for the hand, turned into a list of actions.

The math: inverse kinematics gives the arm angles at each waypoint, q0 and q1. Between
them the arm follows a smooth curve, with t going from 0 to 1 over T seconds:

    q(t) = q0 + b(t) (q1 - q0)        b(t) = 3 t^2 - 2 t^3

b is the only cubic with b(0) = 0, b(1) = 1 and zero speed at both ends. The joints are
fastest halfway, at 1.5 (q1 - q0) / T, so a larger T gives a gentler motion.
"""

import numpy as np

from ik import ARM_JOINTS, palm_down, solve_ik
from scene import MOTOR_TORQUE, TABLE_HEIGHT, TARGET_XY

CONTROL_HZ = 50
MOTORS = [*ARM_JOINTS, "hand_thumb", "hand_fingers"]  # one action: 7 arm angles, 2 hand torques

# Height of the grip point above the table, in metres.
HOVER = 0.15
GRASP = 0.02

# Motor torques: thumb, fingers.
OPEN = [-MOTOR_TORQUE, -MOTOR_TORQUE]
FINGERS_CLOSED = [-MOTOR_TORQUE, MOTOR_TORQUE]
CLOSED = [MOTOR_TORQUE, MOTOR_TORQUE]


def waypoints(cube_xy, target_xy):
    """Return the steps of the task: hand position, height, torques and seconds."""
    return [
        (cube_xy, HOVER, OPEN, 1.5),  # move above the cube
        (cube_xy, GRASP, OPEN, 1.0),  # go down
        (cube_xy, GRASP, FINGERS_CLOSED, 0.5),  # close the fingers
        (cube_xy, GRASP, CLOSED, 0.7),  # then the thumb
        (cube_xy, HOVER, CLOSED, 1.0),  # lift
        (target_xy, HOVER, CLOSED, 1.5),  # carry
        (target_xy, GRASP, CLOSED, 1.0),  # go down
        (target_xy, GRASP, OPEN, 0.6),  # let go
        (target_xy, HOVER, OPEN, 1.0),  # move away
    ]


def plan(model, data, target_xy=TARGET_XY):
    """Return the actions for the whole task, one row per control step, or None if out of reach."""
    qpos = data.qpos.copy()
    arm = [model.joint(name).qposadr[0] for name in ARM_JOINTS]
    cube_xy = data.body("cube").xpos[:2].copy()

    actions = []
    for (x, y), height, torques, seconds in waypoints(cube_xy, target_xy):
        start = qpos[arm].copy()
        goal = solve_ik(model, qpos, np.array([x, y, TABLE_HEIGHT + height]), palm_down())
        if goal is None:
            return None

        steps = round(seconds * CONTROL_HZ)
        for t in np.linspace(0, 1, steps + 1)[1:]:
            blend = 3 * t**2 - 2 * t**3
            actions.append([*(start + blend * (goal - start)), *torques])
        qpos[arm] = goal
    return np.array(actions)
