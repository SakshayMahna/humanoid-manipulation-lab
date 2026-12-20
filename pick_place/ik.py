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

ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
GRIP_SITE = "hand_grip"

MAX_STEPS = 200
MAX_TURN = 0.2  # rad per step
DAMPING = 0.05
POSITION_TOLERANCE = 0.001  # m
ROTATION_TOLERANCE = 0.01  # rad


def palm_down(tilt=20, yaw=15):
    """Hand rotation with the palm down, in degrees: tilt lowers the fingers, yaw turns them left."""
    tilt, yaw = np.deg2rad([tilt, yaw])
    fingers = [np.cos(tilt) * np.cos(yaw), np.cos(tilt) * np.sin(yaw), -np.sin(tilt)]
    thumb = [-np.sin(yaw), np.cos(yaw), 0]
    palm = np.cross(thumb, fingers)
    return np.column_stack([fingers, palm, thumb])


def pose_error(data, position, rotation):
    """Return e: 3 position values, then 3 rotation values (axis times angle)."""
    site = data.site(GRIP_SITE)
    rotation_left = rotation @ site.xmat.reshape(3, 3).T
    quat, rotation_error = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, rotation_left.flatten())
    mujoco.mju_quat2Vel(rotation_error, quat, 1)
    return np.concatenate([position - site.xpos, rotation_error])


def grip_jacobian(model, data, dofs):
    """Return J: one column per arm joint."""
    position, rotation = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, position, rotation, model.site(GRIP_SITE).id)
    return np.vstack([position, rotation])[:, dofs]


def solve_ik(model, qpos, position, rotation):
    """Return the 7 arm angles that reach the pose, or None if it cannot be reached."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos

    joints = [model.joint(name) for name in ARM_JOINTS]
    angles = [joint.qposadr[0] for joint in joints]
    dofs = [joint.dofadr[0] for joint in joints]
    low, high = np.array([joint.range for joint in joints]).T

    for _ in range(MAX_STEPS):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

        e = pose_error(data, position, rotation)
        if np.linalg.norm(e[:3]) < POSITION_TOLERANCE and np.linalg.norm(e[3:]) < ROTATION_TOLERANCE:
            return data.qpos[angles].copy()

        J = grip_jacobian(model, data, dofs)
        dq = J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * np.eye(6), e)
        dq = np.clip(dq, -MAX_TURN, MAX_TURN)
        data.qpos[angles] = np.clip(data.qpos[angles] + dq, low, high)

    return None
