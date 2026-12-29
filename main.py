"""AirGesture: one capture, tracking and interaction loop for all sources."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import yaml

from airgesture.control import Canvas, Pointer, WindowsControl, bindings
from airgesture.gestures import Motion, classify
from airgesture.sources import Frame, frames


def parse_args(argv=None):
    settings = argparse.ArgumentParser(add_help=False)
    settings.add_argument("--config", type=Path, help="YAML hand tracking settings or their directory")
    config = settings.parse_known_args(argv)[0].config
    parser = argparse.ArgumentParser(description=__doc__, parents=[settings])
    parser.add_argument("--mode", choices=("basic", "depth", "stereo", "realsense"), default="basic")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--left-camera", type=int, default=0)
    parser.add_argument("--right-camera", type=int, default=1)
    parser.add_argument("--calibration", type=Path, help="Stereo calibration YAML")
    parser.add_argument("--video", type=Path, help="Replay a video instead of a webcam")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--lite", action="store_true", help="Use the lighter MediaPipe Hands model")
    parser.add_argument("--max-hands", type=int, choices=(1, 2), default=2)
    parser.add_argument("--detection-confidence", type=float, default=0.7)
    parser.add_argument("--tracking-confidence", type=float, default=0.5)
    parser.add_argument("--smoothing", choices=("exponential", "kalman", "none"), default="exponential")
    parser.add_argument("--hand", choices=("Left", "Right"), help="Choose the pointer hand")
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument("--drag", action="store_true", help="Move blocks in the preview")
    tools.add_argument("--image", type=Path, help="Pan an image in the preview")
    tools.add_argument("--control", action="store_true", help="Allow Windows actions while holding F8")
    parser.add_argument("--bindings", type=Path, help="Replace Windows pose bindings with YAML")
    parser.add_argument("--show-depth", action="store_true")
    parser.add_argument("--record", action="store_true", help="Record the annotated view to a new MP4")
    parser.add_argument("--headless", action="store_true", help="Process without a window")
    parser.add_argument("--frames", type=int, help="Stop after this many frames")
    if config:
        path = config / "main_config.yaml" if config.is_dir() else config
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("hand_tracking"), dict):
            parser.error("Expected a hand_tracking mapping in the configuration")
        tracking = data["hand_tracking"]
        if tracking.get("model_complexity", 1) not in (0, 1):
            parser.error("model_complexity must be 0 or 1")
        parser.set_defaults(
            lite=tracking.get("model_complexity") == 0,
            **{
                k: str(tracking[k])
                for k in ("max_hands", "detection_confidence", "tracking_confidence")
                if k in tracking
            },
        )
    args = parser.parse_args(argv)
    if args.max_hands not in (1, 2):
        parser.error("max_hands must be 1 or 2")
    if min(args.width, args.height) < 2 or args.fps <= 0 or (args.frames is not None and args.frames < 1):
        parser.error("Dimensions must exceed one pixel; frame rate and frame limit must be positive")
    if not all(0 < v <= 1 for v in (args.tracking_confidence, args.detection_confidence)):
        parser.error("Confidence must be in (0, 1]")
    if args.mode == "stereo" and (not args.calibration or args.left_camera == args.right_camera):
        parser.error("Stereo needs --calibration and two different camera IDs")
    if args.mode != "stereo" and args.calibration:
        parser.error("--calibration requires --mode stereo")
    if args.video and args.mode not in ("basic", "depth"):
        parser.error("Video replay supports basic and depth modes")
    if args.control and (args.headless or args.video or sys.platform != "win32"):
        parser.error("Windows control requires a live camera and a visible preview on Windows")
    if args.bindings and not args.control:
        parser.error("--bindings requires --control")
    if args.headless and not args.video and not args.frames:
        parser.error("Headless live capture requires --frames")
    return args


def filename(extension: str) -> str:
    return datetime.now().strftime("airgesture_%Y%m%d_%H%M%S_%f.") + extension


def screenshot(view: np.ndarray) -> str:
    path = filename("jpg")
    if not cv2.imwrite(path, view):
        raise OSError(f"Could not save {path}")
    return path


def label(view, text, y):
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(text, font, 0.5, 1)[0][0]
    scale = 0.5 * min(1, max(1, view.shape[1] - 20) / width)
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(view, text, (10, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_hand(view: np.ndarray, points: np.ndarray, show_depth: bool):
    pixels = (points[:, :2] * view.shape[1::-1]).astype(int)
    for a, b in mp.solutions.hands.HAND_CONNECTIONS:
        cv2.line(view, tuple(pixels[a]), tuple(pixels[b]), (160, 224, 255), 2, cv2.LINE_AA)
    for i, pixel in enumerate(pixels):
        color = (82, 235, 115)
        if show_depth:
            z = int(np.clip(128 + (points[i, 2] - points[0, 2]) * 900, 0, 255))
            color = (z, 96, 255 - z)
        cv2.circle(view, tuple(pixel), 4, color, -1, cv2.LINE_AA)


def depth_text(points: np.ndarray, depth: np.ndarray | None) -> str:
    if depth is None:
        return f"index z {points[8, 2] - points[0, 2]:+.3f} rel."
    x, y = np.floor(points[8, :2] * depth.shape[1::-1]).astype(int)
    if 0 <= y < depth.shape[0] and 0 <= x < depth.shape[1] and depth[y, x] > 0:
        return f"index {depth[y, x]:.0f} mm"
    return "index depth unavailable"


class Preview:
    def __init__(self, args):
        self.args = args
        self.landmarks = self.trail = self.stats = True
        self.show_depth = args.show_depth or args.mode != "basic"
        self.image = None
        if args.image:
            self.image = cv2.imread(str(args.image))
            if self.image is None:
                raise ValueError(f"Could not read image: {args.image}")
        self.control = WindowsControl(bindings(args.bindings)) if args.control else None
        self.counts = Counter()
        self.reset()

    def reset(self):
        if self.control:
            self.control.release()
        self.motions: dict[str, Motion] = {}
        self.recent: dict[str, tuple[str, float]] = {}
        self.pointer = Pointer(self.args.smoothing)
        self.owner = None
        self.canvas = None

    def render(self, frame: Frame, hands: list[tuple[str, np.ndarray]]) -> np.ndarray:
        view = frame.color.copy()
        width, height = size = view.shape[1::-1]
        now = frame.timestamp
        if self.show_depth and frame.depth is not None:
            intensity = np.clip(frame.depth * (255 / 2000), 0, 255).astype(np.uint8)
            view = cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO)
            view[frame.depth <= 0] = 0

        labels = Counter(side for side, _ in hands)
        for side in list(self.motions):
            if labels[side] != 1:
                del self.motions[side]
                self.recent.pop(side, None)
        rows = []
        targets = []
        for side, points in hands:
            # MediaPipe normalizes Y by image height, X and Z by width.
            scaled = points * (1, height / width, 1)
            pose = classify(scaled)
            self.counts[pose.name] += 1
            if labels[side] == 1:
                if side not in self.motions:
                    self.motions[side] = Motion()
                motion = self.motions[side]
                event = motion.update(scaled, pose, now)
                if event:
                    self.recent[side] = (event, now)
                    self.counts[event] += 1
                if (not self.args.hand or self.args.hand == side) and pose.name != "unknown":
                    targets.append((side, points, pose))
            text = f"{side}: {pose.name} {pose.pointing} ({sum(pose.fingers)}) palm {pose.orientation}"
            if self.show_depth:
                text += "  " + depth_text(points, frame.depth)
            rows.append(text)
            if side in self.recent and now - self.recent[side][1] < 1:
                rows.append(self.recent[side][0])
            if self.landmarks:
                draw_hand(view, points, self.show_depth)

        side, points, pose = targets[0] if len(targets) == 1 else (None, None, None)
        if side != self.owner or (side is not None and now - self.pointer.last_time > 0.25):
            self.owner = side
            self.pointer = Pointer(self.args.smoothing)
            if self.control:
                self.control.release()
            if self.canvas:
                self.canvas.release()
        point = self.pointer.update(points[8], size, now) if points is not None else None
        name = pose.name if pose else ""
        if self.image is not None or self.args.drag:
            if self.canvas is None:
                self.canvas = Canvas(size, self.image)
            view = self.canvas.render(view, point, name in ("directional_pointing", "l_shape_pointing"))
            rows.append("Hold index + middle together or make an L to grab; X resets")
        if self.control:
            active = self.control.update(pose, point, size)
            rows.insert(
                0, "WINDOWS CONTROL ACTIVE" if active else "Windows paused - hold F8 with one hand tracked"
            )
        if point is not None:
            if self.trail and len(self.pointer.trail) > 1:
                cv2.polylines(view, [np.array(self.pointer.trail, dtype=np.int32)], False, (255, 175, 40), 2)
            cv2.drawMarker(view, point, (0, 245, 255), cv2.MARKER_CROSS, 20, 2)
        for index, row in enumerate(rows):
            label(view, row, 25 + index * 22)
        return view


def run(args):
    preview = Preview(args)
    count = 0
    record = args.record
    writer = None
    with ExitStack() as stack:
        stream = stack.enter_context(
            closing(
                frames(
                    mode=args.mode,
                    camera=args.camera,
                    left_camera=args.left_camera,
                    right_camera=args.right_camera,
                    video=args.video,
                    calibration=args.calibration,
                    width=args.width,
                    height=args.height,
                    fps=args.fps,
                )
            )
        )
        tracker = stack.enter_context(
            mp.solutions.hands.Hands(
                max_num_hands=args.max_hands,
                model_complexity=0 if args.lite else 1,
                min_detection_confidence=args.detection_confidence,
                min_tracking_confidence=args.tracking_confidence,
            )
        )
        if not args.headless:
            stack.callback(cv2.destroyAllWindows)
            print("Q/Esc quit | C capture | R record | D depth | L landmarks | T trail | S stats | X reset")
        if preview.control:
            stack.callback(preview.control.release)
        started = time.monotonic()
        for frame in stream:
            frame.color = cv2.flip(frame.color, 1)
            if frame.depth is not None:
                frame.depth = cv2.flip(frame.depth, 1)
            result = tracker.process(cv2.cvtColor(frame.color, cv2.COLOR_BGR2RGB))
            hands = [
                (side.classification[0].label, np.array([(p.x, p.y, p.z) for p in hand.landmark]))
                for side, hand in zip(
                    result.multi_handedness or [], result.multi_hand_landmarks or [], strict=True
                )
            ]
            view = preview.render(frame, hands)
            count += 1
            if preview.stats:
                fps = count / max(time.monotonic() - started, 0.001)
                label(
                    view,
                    f"{fps:.1f} fps | {len(hands)} hands | Q quit | D depth | C capture | R record",
                    view.shape[0] - 12,
                )
            if record:
                if writer is None:
                    path = filename("mp4")
                    writer = cv2.VideoWriter(
                        path, cv2.VideoWriter_fourcc(*"mp4v"), frame.fps, view.shape[1::-1]
                    )
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise OSError(f"Could not open recording: {path}")
                    print(f"Recording: {path}")
                writer.write(view)
            if not args.headless:
                cv2.imshow("AirGesture", view)
                delay = (
                    max(1, round(1000 * (count / frame.fps - (time.monotonic() - started))))
                    if args.video
                    else 1
                )
                key = cv2.waitKey(delay) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty("AirGesture", cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("c"):
                    print(f"Saved: {screenshot(view)}")
                elif key == ord("r"):
                    record = not record
                    if writer is not None:
                        writer.release()
                        writer = None
                        print("Recording stopped")
                elif key == ord("x"):
                    preview.reset()
                elif key == ord("d"):
                    preview.show_depth = not preview.show_depth
                elif key == ord("l"):
                    preview.landmarks = not preview.landmarks
                elif key == ord("t"):
                    preview.trail = not preview.trail
                elif key == ord("s"):
                    preview.stats = not preview.stats
            if count == args.frames:
                break
    print(f"Processed {count} frames. Pose frames and motion events: {dict(preview.counts)}")


if __name__ == "__main__":
    try:
        run(parse_args())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, cv2.error, yaml.YAMLError) as error:
        sys.exit(f"AirGesture: {error}")
