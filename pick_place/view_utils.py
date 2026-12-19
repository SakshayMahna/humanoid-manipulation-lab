"""Colours, cameras and the viewer."""

import mujoco
import mujoco.viewer
import numpy as np

SKY_TOP = [0.16, 0.36, 0.66]
SKY_HORIZON = [0.98, 0.80, 0.66]
FLOOR_LIGHT = [0.30, 0.52, 0.58]
FLOOR_DARK = [0.22, 0.42, 0.49]
FLOOR_LINES = [0.55, 0.75, 0.78]
HAND_COLOR = [0.2, 0.2, 0.2, 1]

# name: (position, target), in metres; x forward, y left, z up
CAMERAS = {
    "overview": ([1.9, -1.5, 1.6], [0.1, 0, 0.85]),
    "front": ([2.3, 0, 1.3], [0, 0, 0.85]),
    "side": ([0.3, -1.9, 1.1], [0.2, 0, 0.9]),
    "top": ([0.30, 0, 2.2], [0.31, 0, 0.8]),
    "hand": ([0.75, -0.55, 1.15], [0.30, -0.15, 0.88]),
}


def add_style(spec):
    """Colour the sky, floor and hand, and soften the light."""
    for texture in spec.textures:
        if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            texture.rgb1, texture.rgb2 = SKY_HORIZON, SKY_TOP
        elif texture.name == "groundplane":
            texture.rgb1, texture.rgb2 = FLOOR_LIGHT, FLOOR_DARK
            texture.markrgb = FLOOR_LINES
    spec.material("groundplane").reflectance = 0.08

    spec.visual.rgba.haze = [*SKY_HORIZON, 1]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.visual.quality.shadowsize = 4096

    for body in spec.bodies:
        if body.name.startswith("hand_"):
            for geom in body.geoms:
                geom.rgba = HAND_COLOR


def look_at(position, target):
    """Return the camera's right and up directions."""
    forward = np.subtract(target, position)
    right = np.cross(forward, [0, 0, 1])
    up = np.cross(right, forward)
    return np.concatenate([right / np.linalg.norm(right), up / np.linalg.norm(up)])


def add_cameras(spec):
    """Add the fixed cameras and set the starting mouse view."""
    for name, (position, target) in CAMERAS.items():
        camera = spec.worldbody.add_camera(name=name, pos=position, fovy=45)
        camera.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        camera.alt.xyaxes = look_at(position, target)

    spec.stat.center = [0.1, 0, 0.8]
    spec.stat.extent = 1.3
    spec.visual.global_.azimuth = 140
    spec.visual.global_.elevation = -20


def view(model):
    """Open the viewer: [ and ] switch cameras, Esc returns to the mouse."""
    mujoco.viewer.launch(model)
