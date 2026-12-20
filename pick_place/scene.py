"""The manipulation scene: a fixed-base G1 with a Dex2/5 right hand."""

from pathlib import Path

import mujoco

from view_utils import add_cameras, add_style, view

THIRD_PARTY = Path(__file__).parent.parent / "3p"
G1_XML = THIRD_PARTY / "mujoco_menagerie/unitree_g1/scene.xml"
HAND_URDF = THIRD_PARTY / "unitree_ros/robots/dexterous_hand_description/dex2_5/Right_Hand.urdf"

HAND_OFFSET = [0.0415, 0, 0]  # wrist to hand, in metres
GRIP_OFFSET = [0.065, 0.045, 0.005]  # palm to the point between thumb and fingers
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

# The task, in metres: x forward, y left, z up.
TABLE_HEIGHT = 0.75
TABLE_THICKNESS = 0.04
CUBE_SIZE = 0.05
CUBE_XY = [0.30, -0.20]
TARGET_XY = [0.32, -0.05]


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
    hand.body("right_0_link").add_site(name="grip", pos=GRIP_OFFSET)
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


def compensate_gravity(spec):
    """Cancel the robot's own weight, so the arm does not sag."""
    for body in spec.bodies:
        body.gravcomp = 1


def add_table(spec):
    """Add a table in front of the robot."""
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.45, 0, TABLE_HEIGHT - TABLE_THICKNESS / 2],
        size=[0.25, 0.45, TABLE_THICKNESS / 2],
    )


def add_cube(spec):
    """Add the cube, free to move, resting on the table."""
    half = CUBE_SIZE / 2
    cube = spec.worldbody.add_body(name="cube", pos=[*CUBE_XY, TABLE_HEIGHT + half])
    cube.add_freejoint(name="cube")
    cube.add_geom(
        name="cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half, half, half],
        mass=0.05,
        condim=4,
        friction=[1, 0.01, 0.001],
    )


def add_target(spec):
    """Mark where the cube should go, without collisions."""
    spec.worldbody.add_geom(
        name="target",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[*TARGET_XY, TABLE_HEIGHT],
        size=[0.05, 0.001, 0],
        contype=0,
        conaffinity=0,
    )


def build_model():
    """Build the scene and compile it."""
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    fix_base(spec)
    attach_hand(spec)
    add_hand_motor(spec, "hand_thumb", THUMB_JOINTS, THUMB_GAIN)
    add_hand_motor(spec, "hand_fingers", FINGER_JOINTS, FINGER_GAIN)
    compensate_gravity(spec)
    add_table(spec)
    add_cube(spec)
    add_target(spec)
    add_style(spec)
    add_cameras(spec)
    return spec.compile()


def main():
    model = build_model()
    print("nq", model.nq, "nv", model.nv, "nu", model.nu)
    view(model)


if __name__ == "__main__":
    main()
