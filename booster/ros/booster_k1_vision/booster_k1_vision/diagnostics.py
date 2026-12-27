"""ROS-independent measurements for /ball_chase/status."""

import math
from collections import deque
from dataclasses import dataclass


@dataclass
class FrameMetrics:
    """Owned by the inference worker until committed with the result."""

    camera_frame_id: str | None = None
    rgb_depth_skew_ms: float | None = None
    depth_input: str = "missing"
    inference_ms: float | None = None

    def check_pair(self, color_ns, depth_ns, depth_frame, aligned, slop_s):
        """Record the original stamp difference even when optional depth is dropped."""
        if not color_ns or not depth_ns or min(color_ns, depth_ns) <= 0:
            self.depth_input = "invalid_stamp"
            return False
        delta_ns = depth_ns - color_ns
        self.rgb_depth_skew_ms = delta_ns / 1e6
        color_frame = (self.camera_frame_id or "").strip()
        depth_frame = (depth_frame or "").strip()
        if abs(delta_ns) > round(max(slop_s, 0.05) * 1e9):
            self.depth_input = "timestamp_mismatch"
        elif not color_frame or not depth_frame or (aligned and color_frame != depth_frame):
            self.depth_input = "frame_mismatch"
        else:
            self.depth_input = "pending"
            return True
        return False


class VisionDiagnostics:
    """Read and update under the same lock as the node's current target."""

    WINDOW_S = 2.0

    def __init__(self):
        self._completed = deque()
        self._frame = None
        self._updated = None

    def _expire(self, now):
        while self._completed and self._completed[0] <= now - self.WINDOW_S:
            self._completed.popleft()

    def record(self, frame, now):
        self._frame = frame
        self._updated = now
        self._expire(now)
        if frame.inference_ms is not None:
            self._completed.append(now)

    def status(self, target, now):
        self._expire(now)
        frame = self._frame
        return {
            "camera_frame_id": frame.camera_frame_id if frame else None,
            "rgb_depth_skew_ms": frame.rgb_depth_skew_ms if frame else None,
            "depth_input": frame.depth_input if frame else None,
            "depth_source": target.depth_source if target else None,
            "ball_distance_m": math.hypot(*target.optical) if target else None,
            "inference_ms": frame.inference_ms if frame else None,
            "effective_fps": len(self._completed) / self.WINDOW_S,
            "diagnostics_age_s": max(0.0, now - self._updated) if frame else None,
        }
