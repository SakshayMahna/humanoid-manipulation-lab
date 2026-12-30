"""Record the hand GIFs: opening and closing, and holding then dropping a cube.

Run from the repository root:

    uv run python docs/_scripts/week1_assets.py
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "pick_place"))

from robot import RIGHT, build_robot  # noqa: E402
from view_utils import add_cameras, add_style  # noqa: E402

IMAGES = ROOT / "docs/assets/images/week-1"
FPS = 25
OPEN, CLOSE = -0.3, 0.3  # motor torque, Nm

CUBE_IN_PALM = [0.08, 0.04, 0.005]  # in the palm frame, in metres
CUBE_HALF_SIZE = 0.025
STAND_TOP = 0.70


def build_model(with_cube):
    """The robot, with a cube and a stand below the right hand if asked."""
    spec = build_robot()
    add_style(spec)
    add_cameras(spec)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960

    if with_cube:
        cube = spec.worldbody.add_body(name="cube")
        cube.add_freejoint(name="cube")
        cube.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF_SIZE] * 3,
            mass=0.05,
            rgba=[0.85, 0.10, 0.18, 1],
            condim=4,
            friction=[1, 0.01, 0.001],
        )
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.34, -0.10, STAND_TOP / 2],
            size=[0.13, STAND_TOP / 2, 0],
            rgba=[0.95, 0.93, 0.88, 1],
        )
    return spec.compile()


class Recorder:
    """Steps the simulation and keeps the frames."""

    def __init__(self, model, camera):
        self.model, self.data, self.camera = model, mujoco.MjData(model), camera
        self.renderer = mujoco.Renderer(model, height=960, width=1280)
        self.frames = []
        # Left arm down, out of the picture.
        self.data.joint("left_elbow_joint").qpos = self.data.actuator("left_elbow_joint").ctrl = 1.4
        mujoco.mj_forward(model, self.data)

    def hand(self, torque):
        """Set both hand motors to one torque."""
        self.data.actuator(RIGHT.thumb_motor).ctrl = torque
        self.data.actuator(RIGHT.finger_motor).ctrl = torque

    def run(self, seconds, elbow=None, record=True):
        """Step for some seconds, moving the elbow smoothly to a new angle if given."""
        start = self.data.actuator("right_elbow_joint").ctrl[0]
        steps = round(seconds / self.model.opt.timestep)
        steps_per_frame = round(1 / FPS / self.model.opt.timestep)
        for i in range(steps):
            if elbow is not None:
                blend = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / steps)
                self.data.actuator("right_elbow_joint").ctrl = start + blend * (elbow - start)
            mujoco.mj_step(self.model, self.data)
            if record and i % steps_per_frame == 0:
                self.renderer.update_scene(self.data, self.camera)
                image = Image.fromarray(self.renderer.render())
                self.frames.append(image.resize((640, 480), Image.LANCZOS))

    def save(self, name):
        """Save with one shared palette, so the colours do not flicker."""
        samples = [self.frames[i] for i in np.linspace(0, len(self.frames) - 1, 4, dtype=int)]
        sheet = Image.new("RGB", (640, 480 * len(samples)))
        for i, frame in enumerate(samples):
            sheet.paste(frame, (0, 480 * i))
        palette = sheet.quantize(256, method=Image.Quantize.MAXCOVERAGE)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        path = IMAGES / name
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0)
        print(f"{path.relative_to(ROOT)}: {len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


def camera(lookat, distance, azimuth, elevation):
    """Return a free camera looking at a point."""
    cam = mujoco.MjvCamera()
    cam.lookat, cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
    return cam


def open_close():
    """Record the hand opening and closing."""
    rec = Recorder(build_model(with_cube=False), camera([0.29, -0.13, 0.875], 0.34, 235, -25))
    rec.hand(OPEN)
    rec.run(1, record=False)
    for torque in (OPEN, CLOSE, OPEN, CLOSE, OPEN):
        rec.hand(torque)
        rec.run(0.5 if len(rec.frames) == 0 else 1.0)
    rec.save("hand_open_close.gif")


def hold_and_drop():
    """Record the hand holding a cube, lifting it, then dropping it on a stand."""
    rec = Recorder(build_model(with_cube=True), camera([0.31, -0.11, 0.86], 0.56, 235, -15))
    model, data = rec.model, rec.data
    palm, cube = data.body("hand_right_0_link"), data.body("cube")

    # Put the cube in the open palm, weightless until the hand has closed on it.
    data.joint("cube").qpos = [*(palm.xpos + palm.xmat.reshape(3, 3) @ CUBE_IN_PALM), 1, 0, 0, 0]
    gravity = model.opt.gravity.copy()
    model.opt.gravity[:] = 0
    rec.hand(CLOSE)
    rec.run(1.5, record=False)
    model.opt.gravity[:] = gravity
    rec.run(1, record=False)

    before = cube.xpos[2]
    rec.run(0.6)
    rec.run(1.0, elbow=-0.4)
    rec.run(0.8)
    print(f"cube lifted {100 * (cube.xpos[2] - before):.1f} cm")
    rec.hand(OPEN)
    rec.run(1.8)
    print(f"cube ends at height {cube.xpos[2]:.3f} m, stand top at {STAND_TOP} m")
    rec.save("hand_hold_and_drop.gif")


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    open_close()
    hold_and_drop()
