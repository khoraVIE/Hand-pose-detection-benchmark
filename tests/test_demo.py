"""The demo collage's projection: world joints into a method's own camera, then onto the image."""

import numpy as np

from exp.demo import project


def test_project_puts_a_point_on_the_optical_axis_at_the_image_centre_and_scales_to_the_panel() -> None:
    k = dict(fx=100.0, fy=100.0, cx=320.0, cy=240.0, width=640, height=480)
    camera = np.tile(np.eye(4), (2, 1, 1))
    camera[1, 0, 3] = 0.5  # the second frame's camera moved 0.5 m to the right
    joints = np.zeros((2, 21, 3))
    joints[:, :, 2] = 1.0  # one metre in front of the first camera
    pixels = project(joints, camera, k, (320, 240))  # drawn at half size
    assert np.allclose(pixels[0], [160.0, 120.0])
    assert np.allclose(pixels[1], [(100 * -0.5 + 320) / 2, 120.0])  # the point now sits left of centre


def test_project_drops_points_behind_the_camera() -> None:
    k = dict(fx=100.0, fy=100.0, cx=320.0, cy=240.0, width=640, height=480)
    joints = np.full((1, 21, 3), -1.0)
    assert np.isnan(project(joints, np.eye(4)[None], k, (640, 480))).all()
