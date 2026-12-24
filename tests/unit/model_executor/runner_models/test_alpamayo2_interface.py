"""Alpamayo 2 Super requests and the closed-loop session window, without the model."""

import math

import numpy as np
import pytest
from pydantic import ValidationError

from xfuser.interface.fields import ImageInput
from xfuser.model_executor.models.runner_models.alpamayo2 import (
    HISTORY_STEPS,
    STEP_US,
    Alpamayo2Request,
    Alpamayo2Session,
    Alpamayo2SessionOptions,
    Alpamayo2Step,
    Camera,
)

FRAME = ImageInput.from_array(np.zeros((4, 6, 3), dtype=np.uint8))


def _yaw(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _request(**changes):
    data = {
        "cameras": {camera.value: [FRAME] * 4 for camera in Camera},
        "ego_history_xyz": np.zeros((HISTORY_STEPS, 3)).tolist(),
        "ego_history_rot": np.broadcast_to(np.eye(3), (HISTORY_STEPS, 3, 3)).tolist(),
    }
    data.update(changes)
    return Alpamayo2Request.parse(data)


def _step(index, position, rotation):
    return Alpamayo2Step.parse(
        {
            "timestamp_us": index * STEP_US,
            "cameras": {camera.value: FRAME for camera in Camera},
            "ego_position": list(position),
            "ego_rotation": rotation.tolist(),
        }
    )


def test_request_needs_every_camera_with_four_frames():
    cameras = {camera.value: [FRAME] * 4 for camera in Camera}
    del cameras[Camera.front_tele.value]
    with pytest.raises(ValidationError, match="missing \\['camera_front_tele_30fov'\\]"):
        _request(cameras=cameras)
    cameras = {camera.value: [FRAME] * 4 for camera in Camera}
    cameras[Camera.front_wide.value] = [FRAME] * 3
    with pytest.raises(ValidationError, match="expected 4 frames, got 3"):
        _request(cameras=cameras)


def test_unknown_camera_name_is_refused():
    cameras = {camera.value: [FRAME] * 4 for camera in Camera}
    cameras["camera_rear_tele_30fov"] = [FRAME] * 4
    with pytest.raises(ValidationError, match="camera_rear_tele_30fov"):
        _request(cameras=cameras)


def test_history_in_a_world_frame_is_refused():
    history = np.zeros((HISTORY_STEPS, 3))
    history[:, 0] = 100.0 + np.arange(HISTORY_STEPS)
    with pytest.raises(ValidationError, match="last position must be the origin"):
        _request(ego_history_xyz=history.tolist())


def test_session_buffers_then_gives_the_window_in_the_ego_frame_at_t0():
    session = Alpamayo2Session(Alpamayo2SessionOptions())
    heading = math.pi / 2  # driving along world +y
    rotation = _yaw(heading)
    start = np.array([50.0, -20.0, 1.0])
    for index in range(HISTORY_STEPS + 2):
        position = start + np.array([0.0, 1.0, 0.0]) * index
        session.add(_step(index, position, rotation))
        expected = max(HISTORY_STEPS - index - 1, 0)
        assert session.steps_until_ready() == expected

    frames, history_xyz, history_rot, origin, rotation_t0 = session.window()

    np.testing.assert_allclose(history_xyz[-1], 0.0, atol=1e-12)
    np.testing.assert_allclose(history_rot[-1], np.eye(3), atol=1e-12)
    # Earlier poses are straight behind the car: negative x in the ego frame.
    np.testing.assert_allclose(history_xyz[:, 1:], 0.0, atol=1e-9)
    np.testing.assert_allclose(history_xyz[:, 0], np.arange(-(HISTORY_STEPS - 1), 1), atol=1e-9)
    np.testing.assert_allclose(origin, start + np.array([0.0, HISTORY_STEPS + 1, 0.0]))
    assert all(len(camera_frames) == 4 for camera_frames in frames.values())
    # A point 10 m ahead in the ego frame is 10 m along world +y.
    np.testing.assert_allclose(np.array([10.0, 0.0, 0.0]) @ rotation_t0.T + origin, origin + [0.0, 10.0, 0.0])


def test_session_refuses_a_step_that_is_not_one_tenth_of_a_second_later():
    session = Alpamayo2Session(Alpamayo2SessionOptions())
    session.add(_step(0, [0, 0, 0], np.eye(3)))
    with pytest.raises(ValueError, match="this one is 200000 us after"):
        session.add(_step(2, [0, 0, 0], np.eye(3)))
    assert session.steps_until_ready() == HISTORY_STEPS - 1
