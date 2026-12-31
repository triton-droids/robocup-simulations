"""The search order that enlarges the ball's last place before the whole image. No inference."""
from unittest.mock import Mock

import numpy as np
import pytest

from booster_k1_vision.football_detector import FootballDetector

pytest.importorskip('onnxruntime')
RGB = np.zeros((448, 544, 3), np.uint8)
K = np.array([[212.0, 0.0, 272.0], [0.0, 212.0, 224.0], [0.0, 0.0, 1.0]])
DEPTH = np.full((448, 544), 2.0, np.float32)


@pytest.fixture
def run():
    now = [10.0]
    d = FootballDetector('hsl-yolo26n.onnx', confidence=.25, sahi_fallback=True, crop_first=True, clock=lambda: now[0])

    def step(*answers, dt=.1, hint=None):
        now[0] += dt
        d._detect_boxes = Mock(side_effect=answers)
        point = d.detect(RGB, DEPTH, K, roi_hint_uv=hint, roi_zoom_enable=True)
        return point and point[:2], d.last_search, [c.args[0].shape[0] for c in d._detect_boxes.call_args_list]
    return step


BALL = (.9, 136, 112, 20, 20)   # in the middle of a 272 x 224 crop


def test_followed_ball_costs_one_inference_with_a_whole_image_every_second(run):
    assert run([(.9, 300, 250, 20, 20)]) == ((300, 250), 'full', [448])
    assert run([BALL]) == ((300, 250), 'crop', [224])
    # The same ball in both: the crop's better box wins.
    assert run([BALL], [(.27, 302, 250, 14, 20)], dt=.95) == ((300, 250), 'full', [224, 448])


def test_better_ball_elsewhere_takes_over(run):
    run([(.9, 300, 250, 20, 20)])
    assert run([(.5, 136, 112, 20, 20)], [(.9, 100, 300, 20, 20)], dt=1.01, hint=(300, 250))[0] == (100, 300)


def test_lost_ball_tries_one_tile_per_frame(run):
    seen = [run([], [])[2] for _ in range(4)]
    assert seen == [[448, 249]] * 4
    assert run([], [(.8, 150, 120, 20, 20)])[1] == 'sahi'


def test_one_miss_keeps_the_place_and_a_box_cut_by_the_crop_is_ignored(run):
    run([(.9, 300, 250, 20, 20)])
    assert run([(.9, 10, 112, 20, 20)], [], [])[0] is None
    assert run([BALL])[1] == 'crop'
    assert run([], [], dt=1.5)[2] == [448, 249]
