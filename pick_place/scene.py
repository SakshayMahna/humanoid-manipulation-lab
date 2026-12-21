"""The manipulation scene: the robot at a table with a cube and a target."""

import mujoco
import numpy as np

from robot import build_robot
from view_utils import add_cameras, add_style, view

# In metres: x forward, y left, z up.
TABLE_HEIGHT = 0.75
TABLE_THICKNESS = 0.04
CUBE_SIZE = 0.05
CUBE_REST_HEIGHT = TABLE_HEIGHT + CUBE_SIZE / 2  # centre of the cube on the table
CUBE_XY = [0.28, -0.20]
TARGET_XY = [0.32, -0.05]
TARGET_RADIUS = 0.05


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
    cube = spec.worldbody.add_body(name="cube", pos=[*CUBE_XY, CUBE_REST_HEIGHT])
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
        size=[TARGET_RADIUS, 0.001, 0],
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


def place_cube(data, xy, turn):
    """Put the cube on the table, turned by some degrees."""
    half_turn = np.deg2rad(turn) / 2
    data.joint("cube").qpos = [*xy, CUBE_REST_HEIGHT, np.cos(half_turn), 0, 0, np.sin(half_turn)]


def turn_of(cube):
    """Return how far the cube is turned, in degrees. Every 90 degrees it looks the same."""
    x_axis = cube.xmat.reshape(3, 3)[:, 0]
    turn = np.degrees(np.arctan2(x_axis[1], x_axis[0]))
    return (turn + 45) % 90 - 45


def main():
    model = build_model()
    print("nq", model.nq, "nv", model.nv, "nu", model.nu)
    view(model)


if __name__ == "__main__":
    main()
