"""The robot: a fixed-base G1 with a Dex2/5 hand on each arm."""

from pathlib import Path

import mujoco
import numpy as np

THIRD_PARTY = Path(__file__).parent.parent / "3p"
G1_XML = THIRD_PARTY / "mujoco_menagerie/unitree_g1/scene.xml"
HAND_DIR = THIRD_PARTY / "unitree_ros/robots/dexterous_hand_description/dex2_5"

CONTROL_HZ = 50  # actions per second

ARM_PARTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")

# Stiffness and damping Unitree uses on the real arm (xr_teleoperate).
ARM_GAINS = (80, 3)  # kp, kd
WRIST_GAINS = (40, 1.5)

HAND_OFFSET = [0.0415, 0, 0]  # wrist to hand, in metres
GRIP_OFFSET = [0.075, 0.045, 0.005]  # palm to the point between thumb and fingers, right hand

# Real hand: one motor for the thumb, one for all four fingers, torque control only.
THUMB = ("11", "12")
FINGERS = ("21", "22", "31", "32", "41", "42", "51", "52")
MOTOR_TORQUE = 0.3  # Nm, limit of the real motors

# Assumed: how motor torque reaches the joints is not published. These values are
# from Unitree's simulator (unitree_sim_isaaclab, robots/dex2_5_hand.py).
THUMB_GAIN = 2.0  # joint torque per motor torque
FINGER_GAIN = 1.0
JOINT_DAMPING = 0.1
JOINT_ARMATURE = 0.001

# Our guess: Unitree's simulator pulls both joints equally, but then the fingers fold shut.
TIP_SHARE = 0.4  # pull on the end joint, compared with the first joint


class Arm:
    """One arm and its hand. The left one is the right one with y flipped."""

    def __init__(self, side):
        self.side = side
        self.mirror = 1 if side == "right" else -1
        self.joints = [f"{side}_{part}_joint" for part in ARM_PARTS]
        self.grip_site = f"hand_{side}_grip"
        self.thumb_motor = f"hand_{side}_thumb"
        self.finger_motor = f"hand_{side}_fingers"
        self.motors = [*self.joints, self.thumb_motor, self.finger_motor]  # one action: 7 angles, 2 torques

    def palm_down(self, tilt=20, yaw=0):
        """Hand rotation with the palm down, in degrees: tilt lowers the fingers, yaw turns them inwards."""
        tilt, yaw = np.deg2rad([tilt, yaw])
        fingers = [np.cos(tilt) * np.cos(yaw), self.mirror * np.cos(tilt) * np.sin(yaw), -np.sin(tilt)]
        thumb = [-np.sin(yaw), self.mirror * np.cos(yaw), 0]
        return np.column_stack([fingers, np.cross(thumb, fingers), thumb])

    def set_gains(self, spec):
        """Set the motors to torque = kp (target - angle) - kd speed."""
        for name in self.joints:
            kp, kd = WRIST_GAINS if "wrist" in name else ARM_GAINS
            motor = spec.actuator(name)
            motor.gainprm[0] = kp
            motor.biasprm[1] = -kp
            motor.biasprm[2] = -kd

    def add_hand(self, spec):
        """Replace the rubber hand with the Dex2/5 and its two motors."""
        wrist = spec.body(f"{self.side}_wrist_yaw_link")
        for geom in list(wrist.geoms):
            if geom.meshname == f"{self.side}_rubber_hand":
                spec.delete(geom)

        hand = mujoco.MjSpec.from_file(str(HAND_DIR / f"{self.side.capitalize()}_Hand.urdf"))
        palm = hand.body(f"{self.side}_0_link")
        x, y, z = GRIP_OFFSET
        palm.add_site(name=f"{self.side}_grip", pos=[x, self.mirror * y, z])
        wrist.add_frame(pos=HAND_OFFSET).attach_body(palm, "hand_", "")

        self._add_motor(spec, self.thumb_motor, THUMB, THUMB_GAIN)
        self._add_motor(spec, self.finger_motor, FINGERS, FINGER_GAIN)

    def _add_motor(self, spec, name, parts, gain):
        """Drive a group of joints with one motor: positive torque closes, negative opens."""
        tendon = spec.add_tendon(name=name)
        for part in parts:
            joint = spec.joint(f"hand_{self.side}_{part}_joint")
            joint.damping = [JOINT_DAMPING, 0, 0]
            joint.armature = JOINT_ARMATURE
            closing = np.sign(sum(joint.range))  # open at 0, closed at the other limit
            share = TIP_SHARE if part.endswith("2") else 1
            tendon.wrap_joint(joint.name, closing * gain * share)

        motor = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_TENDON)
        motor.set_to_motor()
        motor.ctrlrange = [-MOTOR_TORQUE, MOTOR_TORQUE]


LEFT, RIGHT = Arm("left"), Arm("right")


def fix_base(spec):
    """Fix the pelvis in place."""
    for key in list(spec.keys):
        spec.delete(key)
    spec.delete(spec.joint("floating_base_joint"))


def compensate_gravity(spec):
    """Cancel the robot's own weight, through the arm motors as on the real robot."""
    for body in spec.bodies:
        body.gravcomp = 1
    for arm in (LEFT, RIGHT):
        for name in arm.joints:
            joint = spec.joint(name)
            joint.actgravcomp = True  # counts against the motor's torque limit
            joint.actfrcrange = spec.actuator(name).forcerange
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE


def build_robot():
    """Return the robot on an empty floor, ready for more objects."""
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    fix_base(spec)
    for arm in (LEFT, RIGHT):
        arm.set_gains(spec)
        arm.add_hand(spec)
    compensate_gravity(spec)
    return spec
