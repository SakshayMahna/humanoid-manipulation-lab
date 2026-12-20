"""Inverse kinematics: find the arm angles that put the hand at a chosen pose.

The math, repeated until the error is small (damped least squares):

    e  = [target position - hand position, rotation left to the target]    6 values
    J  = how the hand moves when each joint turns                          6 x 7
    dq = J^T (J J^T + d^2 I)^-1 e                                          7 joint turns
    q  = q + dq

For small turns the hand moves by J dq, so we want J dq = e. This dq is the one that
minimises |J dq - e|^2 + d^2 |dq|^2: reach the target, but without large turns. The
damping d matters near a straight arm, where a small hand motion needs huge turns.
"""

import mujoco
import numpy as np

MAX_STEPS = 200
MAX_TURN = 0.2  # rad per step
DAMPING = 0.05
POSITION_TOLERANCE = 0.001  # m
ROTATION_TOLERANCE = 0.01  # rad


class ArmIK:
    """Inverse kinematics for a chain of joints that moves one site."""

    def __init__(self, model, joint_names, site_name):
        self.model = model
        self.data = mujoco.MjData(model)  # own copy, so solving never moves the simulation
        self.site = model.site(site_name).id

        joints = [model.joint(name) for name in joint_names]
        self.angles = [joint.qposadr[0] for joint in joints]
        self.dofs = [joint.dofadr[0] for joint in joints]
        self.low, self.high = np.array([joint.range for joint in joints]).T

    def error(self, position, rotation):
        """Return e: 3 position values, then 3 rotation values (axis times angle)."""
        rotation_left = rotation @ self.data.site_xmat[self.site].reshape(3, 3).T
        quat, rotation_error = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(quat, rotation_left.flatten())
        mujoco.mju_quat2Vel(rotation_error, quat, 1)
        return np.concatenate([position - self.data.site_xpos[self.site], rotation_error])

    def jacobian(self):
        """Return J: one column per joint."""
        position, rotation = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, position, rotation, self.site)
        return np.vstack([position, rotation])[:, self.dofs]

    def solve(self, qpos, position, rotation):
        """Return the joint angles that reach the pose, starting from qpos, or None if out of reach."""
        self.data.qpos[:] = qpos
        for _ in range(MAX_STEPS):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

            e = self.error(position, rotation)
            if np.linalg.norm(e[:3]) < POSITION_TOLERANCE and np.linalg.norm(e[3:]) < ROTATION_TOLERANCE:
                return self.data.qpos[self.angles].copy()

            J = self.jacobian()
            dq = J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * np.eye(6), e)
            dq = np.clip(dq, -MAX_TURN, MAX_TURN)
            self.data.qpos[self.angles] = np.clip(self.data.qpos[self.angles] + dq, self.low, self.high)

        return None
