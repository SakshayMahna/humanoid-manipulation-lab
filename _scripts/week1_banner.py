"""Header banner for the Week 1 post: the right hand lifting the cube. No text: the theme draws the title on top.

Run from the repository root:

    uv run python docs/_scripts/week1_banner.py
"""

import sys
from pathlib import Path

import mujoco
from PIL import Image

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "pick_place"))

from env import PickPlaceEnv  # noqa: E402
from scripted_policy import ScriptedPolicy  # noqa: E402

IMAGE = ROOT / "docs/assets/images/week-1/banner.png"
WIDTH, HEIGHT = 1280, 400
SEED = 3
LIFTED = 280  # control steps: the cube is up, before the carry


def camera():
    """Look at the robot from the front right, leaving room on the left for the title."""
    cam = mujoco.MjvCamera()
    cam.lookat, cam.distance, cam.azimuth, cam.elevation = [0.35, 0.20, 0.97], 0.95, 215, -12
    return cam


def main():
    env = PickPlaceEnv()
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = WIDTH, HEIGHT
    env.reset(SEED)
    for action in ScriptedPolicy(env.model, env.arm).plan(env.data)[:LIFTED]:
        env.step(action)

    with mujoco.Renderer(env.model, HEIGHT, WIDTH) as renderer:
        renderer.update_scene(env.data, camera())
        Image.fromarray(renderer.render()).save(IMAGE)
    print(f"{IMAGE.relative_to(ROOT)}: cube at height {env.data.body('cube').xpos[2]:.2f} m")


if __name__ == "__main__":
    main()
