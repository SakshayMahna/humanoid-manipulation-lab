"""Record the scripted pick and place, once with each arm. Needs ffmpeg.

Run from the repository root:

    uv run python docs/_scripts/pick_place_video.py
"""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "pick_place"))

from robot import CONTROL_HZ, LEFT, RIGHT  # noqa: E402
from scene import CUBE_XY, TARGET_XY, build_model  # noqa: E402
from scripted_policy import ScriptedPolicy  # noqa: E402

VIDEOS = ROOT / "docs/assets/videos"
WIDTH, HEIGHT = 1280, 720
HOLD_SECONDS = 1  # keep filming after the last action


def on_side(arm, xy):
    """Move a point to the side of the arm."""
    return [xy[0], -arm.mirror * abs(xy[1])]


def camera(arm):
    """Look at the table from the front, on the side of the arm."""
    cam = mujoco.MjvCamera()
    cam.lookat, cam.distance = [0.22, -0.10 * arm.mirror, 0.88], 0.75
    cam.azimuth, cam.elevation = 180 - 40 * arm.mirror, -22
    return cam


def record(arm):
    """Film one pick and place with this arm, on its own side of the table."""
    model = build_model()
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    target = on_side(arm, TARGET_XY)
    model.geom("target").pos[:2] = target

    data = mujoco.MjData(model)
    data.joint("cube").qpos[:2] = on_side(arm, CUBE_XY)
    mujoco.mj_forward(model, data)

    actions = ScriptedPolicy(model, arm).plan(data, target)
    actions = np.concatenate([actions, np.repeat(actions[-1:], HOLD_SECONDS * CONTROL_HZ, axis=0)])
    motors = [model.actuator(name).id for name in arm.motors]
    physics_steps = round(1 / CONTROL_HZ / model.opt.timestep)

    path = VIDEOS / f"pick_place_{arm.side}.mp4"
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{WIDTH}x{HEIGHT}", "-r", str(CONTROL_HZ), "-i", "-"]
    command += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    view, highest = camera(arm), 0
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        for action in actions:
            data.ctrl[motors] = action
            mujoco.mj_step(model, data, physics_steps)
            highest = max(highest, data.body("cube").xpos[2])
            renderer.update_scene(data, view)
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        sys.exit("ffmpeg failed")

    miss = 100 * np.linalg.norm(data.body("cube").xpos[:2] - target)
    print(
        f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.1f} MB, "
        f"cube lifted to {highest:.2f} m, placed {miss:.1f} cm from the target"
    )


if __name__ == "__main__":
    VIDEOS.mkdir(parents=True, exist_ok=True)
    for arm in (RIGHT, LEFT):
        record(arm)
