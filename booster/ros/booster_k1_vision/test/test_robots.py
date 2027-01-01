"""Robots: found by the ball's own inference, placed on the floor, and never in the ball's way."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from booster_k1_vision import core
from booster_k1_vision.football_detector import FootballDetector

OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])  # optical axes in a level base frame
K = np.array([[200., 0., 320.], [0., 200., 240.], [0., 0., 1.]])


def test_floor_point():
    def at(u, v, r=OPTICAL, z=1., floor=0., top=240):
        return core.standing_on_floor(u, top, v, K, r, np.array([.5, 0., z]), floor, 12.)
    np.testing.assert_allclose(at(320, 340)[0], [2.5, 0.])   # 100 px down: 2 m ahead of the camera
    assert at(320, 340)[1] == pytest.approx(1.)              # up to the horizon: as high as the camera
    assert at(320, 340, top=320)[1] == pytest.approx(.2)     # a ball
    np.testing.assert_allclose(at(220, 340)[0], [2.5, 1.])   # left in the image is +y
    np.testing.assert_allclose(at(320, 340, z=.4, floor=-.6)[0], [2.5, 0.])   # odom at the trunk's height
    assert at(320, 240) is None and at(320, 200) is None     # horizon, above it
    assert at(320, 250) is None                              # 20 m
    assert at(320, 340, z=-.1) is None
    a = np.radians(20)                                       # head 20 deg down: 1 m to the floor, 1 m tall
    down = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ OPTICAL
    place, height = at(320, 240, down, top=240 - 200 * np.tan(a))
    np.testing.assert_allclose(place, [.5 + 1 / np.tan(a), 0.])
    assert height == pytest.approx(1.)


def test_robots_come_from_the_same_inference_and_do_not_change_the_ball():
    pytest.importorskip('onnxruntime')
    d = FootballDetector('hsl-yolo26n.onnx', confidence=.25)
    p = np.zeros((1, 11, 5), np.float32)
    p[0, :4, 0], p[0, 4, 0] = [320, 400, 20, 20], .9          # ball
    p[0, :4, 1], p[0, 6, 1] = [100, 300, 80, 200], .8         # robot
    p[0, :4, 2], p[0, 6, 2] = [104, 300, 80, 200], .6         # the same one again
    p[0, :4, 3], p[0, 6, 3] = [630, 300, 60, 200], .5         # cut by the right edge
    p[0, :4, 4], p[0, 6, 4] = [400, 300, 60, 200], .1         # too unsure
    d._infer_image = Mock(return_value=p)
    image, depth = np.zeros((480, 640, 3), np.uint8), np.full((480, 640), 2., np.float32)  # 80 px padding above
    assert d.detect(image, depth, K)[:2] == pytest.approx((320, 320))
    np.testing.assert_allclose(d.last_robots, [[.8, 100, 220, 80, 200], [.5, 620, 220, 40, 200]], atol=1e-5)
    assert d._infer_image.call_count == 1
    d._infer_image = Mock(return_value=np.zeros_like(p))
    assert d.detect(image, depth, K) is None and d.last_robots == []
    d._infer_image = Mock(side_effect=RuntimeError)
    with pytest.raises(RuntimeError):
        d.detect(image, depth, K)
    assert d.last_robots is None                              # not those of the image before


def test_node_publishes_robots_and_a_fault_there_leaves_the_ball():
    rclpy = pytest.importorskip('rclpy')
    from geometry_msgs.msg import TransformStamped
    from booster_k1_vision.vision_node import BallChaseVision
    from test_vision_node import blank, frame

    class Detector:
        last_confidence = .9
        last_robots = None
        # feet at v 100; cut by the lower edge; a ball
        found = [(.8, 80., 70., 20., 60.), (.7, 40., 90., 20., 60.), (.78, 80., 90., 20., 20.)]

        def detect(self, *args, **kwargs):
            self.last_robots = self.found
            return core.detect_ball(*args[:3])

    rclpy.init(args=['--ros-args', '-p', 'detector:=orange_test', '-p', 'world_model:=false'])
    n = BallChaseVision()
    try:
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = 'odom', 'base_link'
        t.transform.translation.x = 1.      # z = 0: the trunk, as on the K1
        t.transform.rotation.z = t.transform.rotation.w = .5 ** .5    # turned left by 90 deg
        n._tf_buffer.set_transform_static(t, 'test')
        for foot, z in (('left', -.7), ('right', -.76)):              # the left one is in the air
            t = TransformStamped()
            t.header.frame_id, t.child_frame_id = 'base_link', f'{foot}_ankle_roll_link'
            t.transform.translation.z, t.transform.rotation.w = z, 1.
            n._tf_buffer.set_transform_static(t, 'test')
        n._detector, n._robots_publisher = Detector(), Mock()
        sent = lambda: json.loads(n._robots_publisher.publish.call_args.args[0].data)
        n._process_frame(*frame(n))
        assert n._valid
        whole, cut, ball = sent()['robots']
        assert whole['position_robot'] == pytest.approx([2., -.01], abs=.01)
        assert whole['position'] == pytest.approx([1.01, 2.], abs=.01)
        assert whole['box'] == [70., 40., 20., 60.] and whole['whole'] and whole['plausible']
        assert whole['height_m'] == pytest.approx(1.2, abs=.01)
        assert cut['position_robot'] is None and not cut['whole'] and not cut['plausible']
        assert ball['height_m'] == pytest.approx(.4, abs=.01) and not ball['plausible']

        color, depth, info = frame(n)
        n._process_frame(blank(color), depth, info)                   # no ball, the robots all the same
        assert not n._valid and len(sent()['robots']) == 3
        Detector.found = []
        n._process_frame(*frame(n))
        assert sent()['robots'] == []
        calls = n._robots_publisher.publish.call_count
        Detector.found = None                                         # whole image not searched
        n._process_frame(*frame(n))
        assert n._valid and n._robots_publisher.publish.call_count == calls
        Detector.found = [(.8, 80., 60., 20., 80.)]
        n._robots_publisher.publish.side_effect = RuntimeError('injected')
        n._process_frame(*frame(n))
        assert n._valid
    finally:
        n.destroy_node()
        rclpy.shutdown()
