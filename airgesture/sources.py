"""Camera and replay frames. Metric depth is aligned to color and expressed in mm."""

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml


@dataclass
class Frame:
    color: np.ndarray
    depth: np.ndarray | None
    timestamp: float
    fps: float


class Stereo:
    def __init__(self, size: tuple[int, int], calibration: Path):
        data = yaml.safe_load(calibration.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Stereo calibration must be a YAML mapping")
        if (data.get("image_width"), data.get("image_height")) != size:
            raise ValueError(f"Calibrate both cameras for {size[0]}x{size[1]}")
        self.maps = []
        rectified = "baseline_cm" in data
        keys = (
            ("baseline_cm", "focal_length_px")
            if rectified
            else (
                "camera_matrix_left",
                "distortion_left",
                "camera_matrix_right",
                "distortion_right",
                "R",
                "T",
            )
        )
        missing = [key for key in keys if data.get(key) is None]
        if missing:
            raise ValueError(f"{calibration} needs a value for {', '.join(missing)}")
        if rectified:
            # Only for a pair that already produces rectified frames.
            baseline, focal = (float(data[key]) for key in keys)
            if baseline <= 0 or focal <= 0:
                raise ValueError("Stereo baseline and focal length must be positive")
            self.factor = baseline * 10 * focal
        else:
            left, dl, right, dr, rotation, translation = (
                np.asarray(data[key], dtype=np.float64) for key in keys
            )
            r1, r2, p1, p2, *_ = cv2.stereoRectify(
                left,
                dl,
                right,
                dr,
                size,
                rotation,
                translation,
                flags=cv2.CALIB_ZERO_DISPARITY,
                alpha=0,
            )
            for camera, distortion, rectification, projection in ((left, dl, r1, p1), (right, dr, r2, p2)):
                self.maps.append(
                    cv2.initUndistortRectifyMap(
                        camera, distortion, rectification, projection, size, cv2.CV_16SC2
                    )
                )
            self.factor = -p2[0, 3]  # T in mm; focal length in pixels.
        if not np.isfinite(self.factor) or self.factor <= 0:
            raise ValueError("Expected a positive focal length and horizontal left-to-right baseline")
        self.matcher = cv2.StereoBM_create(numDisparities=80, blockSize=21)

    def measure(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if left.shape != right.shape:
            raise ValueError("Stereo frames must have the same dimensions")
        if self.maps:
            left = cv2.remap(left, *self.maps[0], cv2.INTER_LINEAR)
            right = cv2.remap(right, *self.maps[1], cv2.INTER_LINEAR)
        disparity = (
            self.matcher.compute(
                cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            ).astype(np.float32)
            / 16
        )
        depth = np.divide(self.factor, disparity, out=np.zeros_like(disparity), where=disparity > 0)
        return left, depth


def realsense(width: int = 640, height: int = 480, fps: int = 30) -> Iterator[Frame]:
    try:
        import pyrealsense2 as rs
    except ImportError as error:
        raise RuntimeError("RealSense mode needs pyrealsense2; install it with pip") from error

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    try:
        profile = pipeline.start(config)
    except RuntimeError as error:
        raise RuntimeError(f"RealSense cannot stream {width}x{height} at {fps} fps: {error}") from error
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale() * 1000
        align = rs.align(rs.stream.color)
        while True:
            pair = align.process(pipeline.wait_for_frames(5000))
            color, depth = pair.get_color_frame(), pair.get_depth_frame()
            if not color or not depth:
                raise RuntimeError("RealSense did not deliver an aligned frame pair")
            yield Frame(
                np.asanyarray(color.get_data()),
                np.asanyarray(depth.get_data()).astype(np.float32) * scale,
                time.monotonic(),
                fps,
            )
    finally:
        pipeline.stop()


def frames(
    *,
    mode: str,
    camera: int,
    left_camera: int,
    right_camera: int,
    video: Path | None,
    calibration: Path | None,
    width: int,
    height: int,
    fps: float,
) -> Iterator[Frame]:
    if mode == "realsense":
        yield from realsense(width, height, round(fps))
        return

    with ExitStack() as stack:
        sources = [left_camera, right_camera] if mode == "stereo" else [str(video) if video else camera]
        captures = []
        for source in sources:
            capture = cv2.VideoCapture(source)
            stack.callback(capture.release)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open input {source}")
            if not video:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                capture.set(cv2.CAP_PROP_FPS, fps)
            captures.append(capture)

        rate = captures[0].get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate <= 0:
            if video:
                raise ValueError("Cannot determine video frame rate")
            print(f"Camera did not report a frame rate; using the requested {fps} fps for recording")
            rate = fps
        index = 0
        stereo = None
        size = None
        while True:
            # Grab both cameras before decoding either one.
            if not all(capture.grab() for capture in captures):
                if not video or not index:
                    raise RuntimeError(f"Input stopped before frame {index + 1}")
                reported = captures[0].get(cv2.CAP_PROP_FRAME_COUNT)
                if index < reported < math.inf:
                    # A losslessly trimmed clip counts its hidden frames, so this need not be damage.
                    print(
                        f"Video ended after {index} of {reported:.0f} reported frames; may be incomplete",
                        file=sys.stderr,
                    )
                return
            images = []
            for capture in captures:
                ok, image = capture.retrieve()
                if not ok or image is None:
                    raise RuntimeError(f"Could not decode frame {index + 1}")
                images.append(image)
            color, depth = images[0], None
            if size is None:
                size = color.shape[1::-1]
                if min(size) < 2:
                    raise ValueError("Input width and height must both exceed one pixel")
            elif color.shape[1::-1] != size:
                raise RuntimeError("Input dimensions changed; restart with the new resolution")
            if mode == "stereo":
                if calibration is None:
                    raise ValueError("Stereo mode requires --calibration")
                if stereo is None:
                    stereo = Stereo(color.shape[1::-1], calibration)
                color, depth = stereo.measure(color, images[1])
            yield Frame(color, depth, index / rate if video else time.monotonic(), rate)
            index += 1
