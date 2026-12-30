"""Make a small grid video of a few recorded demonstrations, replayed from their saved states. Needs ffmpeg.

Run from the repository root:

    uv run python pick_place/record_demos.py  # first, if data/demos.npz is missing
    uv run python docs/_scripts/demo_collage.py
"""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "pick_place"))

from record_demos import FILE  # noqa: E402
from robot import CONTROL_HZ  # noqa: E402
from scene import build_model  # noqa: E402

VIDEO = ROOT / "docs/assets/videos/demo_collage.mp4"
CORNERS = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]  # forward, left, turn: one demo near each, in a 2 x 2 grid
WIDTH, HEIGHT = 480, 360  # one tile
EVERY = 2  # draw every second step, 25 frames per second


def camera():
    """Look at the table from the front, on the right arm's side."""
    cam = mujoco.MjvCamera()
    cam.lookat, cam.distance, cam.azimuth, cam.elevation = [0.24, -0.11, 0.86], 0.85, 140, -25
    return cam


def most_different(observations):
    """Pick the demos whose start is closest to each corner of the start area, with the largest turns."""
    start = observations[:, 0]
    turn = np.arctan2(start[:, 12], start[:, 13])  # 4 x the cube turn, see env.observe()
    values = np.column_stack([start[:, 9], start[:, 10], turn])
    scaled = (values - values.mean(0)) / np.ptp(values, 0)
    return [int(np.argmax(scaled @ corner)) for corner in CORNERS]


def main():
    demos = np.load(FILE)
    picked = most_different(demos["observations"])
    model = build_model()
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    data = mujoco.MjData(model)
    font = ImageFont.load_default(20)

    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{2 * WIDTH}x{2 * HEIGHT}", "-r", str(CONTROL_HZ // EVERY), "-i", "-"]
    command += ["-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(VIDEO)]
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)

    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        for step in range(0, demos["states"].shape[1], EVERY):
            tiles = []
            for demo in picked:
                state = demos["states"][demo, step]
                data.qpos, data.qvel = state[: model.nq], state[model.nq :]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera())
                image = Image.fromarray(renderer.render())
                ImageDraw.Draw(image).text((12, 10), f"cube {demos['seeds'][demo]}", font=font, fill="white")
                tiles.append(np.array(image))
            ffmpeg.stdin.write(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]).tobytes())

    ffmpeg.stdin.close()
    if ffmpeg.wait():
        sys.exit("ffmpeg failed")
    seeds = [int(demos["seeds"][i]) for i in picked]
    print(f"{VIDEO.relative_to(ROOT)}: cubes {seeds}, {VIDEO.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
