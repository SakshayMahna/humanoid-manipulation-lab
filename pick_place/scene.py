"""The manipulation scene: a fixed-base G1 with a Dex2/5 right hand."""

from pathlib import Path

import mujoco

from view_utils import add_cameras, add_style, view

THIRD_PARTY = Path(__file__).parent.parent / "3p"
G1_XML = THIRD_PARTY / "mujoco_menagerie/unitree_g1/scene.xml"
HAND_URDF = THIRD_PARTY / "unitree_ros/robots/dexterous_hand_description/dex2_5/Right_Hand.urdf"

HAND_OFFSET = [0.0415, 0, 0]  # wrist to hand, in metres
THUMB_JOINTS = ["hand_right_11_joint", "hand_right_12_joint"]
FINGER_JOINTS = [f"hand_right_{finger}{part}_joint" for finger in (2, 3, 4, 5) for part in (1, 2)]

# Real hand: one motor for the thumb, one for all four fingers, torque control only.
MOTOR_TORQUE = 0.3  # Nm, limit of the real motors

# Assumed: how motor torque reaches the joints is not published. These values are
# from Unitree's simulator (unitree_sim_isaaclab, robots/dex2_5_hand.py).
THUMB_GAIN = -2.0  # joint torque per motor torque; negative because the thumb closes backwards
FINGER_GAIN = 1.0
JOINT_DAMPING = 0.1
JOINT_ARMATURE = 0.001


def fix_base(spec):
    """Fix the pelvis in place."""
    for key in list(spec.keys):
        spec.delete(key)
    spec.delete(spec.joint("floating_base_joint"))


def attach_hand(spec):
    """Replace the right rubber hand with the Dex2/5."""
    wrist = spec.body("right_wrist_yaw_link")
    for geom in list(wrist.geoms):
        if geom.meshname == "right_rubber_hand":
            spec.delete(geom)

    hand = mujoco.MjSpec.from_file(str(HAND_URDF))
    mount = wrist.add_frame(pos=HAND_OFFSET)
    mount.attach_body(hand.body("right_0_link"), "hand_", "")


def add_hand_motor(spec, name, joint_names, gain):
    """Drive a group of joints with one motor: positive torque closes, negative opens."""
    tendon = spec.add_tendon(name=name)
    for joint_name in joint_names:
        joint = spec.joint(joint_name)
        joint.damping = [JOINT_DAMPING, 0, 0]
        joint.armature = JOINT_ARMATURE
        tendon.wrap_joint(joint_name, gain)

    motor = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_TENDON)
    motor.set_to_motor()
    motor.ctrlrange = [-MOTOR_TORQUE, MOTOR_TORQUE]


def build_model():
    """Build the scene and compile it."""
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    fix_base(spec)
    attach_hand(spec)
    add_hand_motor(spec, "hand_thumb", THUMB_JOINTS, THUMB_GAIN)
    add_hand_motor(spec, "hand_fingers", FINGER_JOINTS, FINGER_GAIN)
    add_style(spec)
    add_cameras(spec)
    return spec.compile()


def main():
    model = build_model()
    print("nq", model.nq, "nv", model.nv, "nu", model.nu)
    view(model)


if __name__ == "__main__":
    main()
