"""The manipulation scene: the robot at a table with a cube and a target."""

import mujoco

from robot import build_robot
from view_utils import add_cameras, add_style, view

# In metres: x forward, y left, z up.
TABLE_HEIGHT = 0.75
TABLE_THICKNESS = 0.04
CUBE_SIZE = 0.05
CUBE_XY = [0.30, -0.20]
TARGET_XY = [0.32, -0.05]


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
    spec = build_robot()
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
