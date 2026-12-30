"""AirGesture: one capture, tracking and interaction loop for all sources."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import yaml

from airgesture.control import (
    DEFAULT_BINDINGS,
    FONT,
    POSES,
    ZONE,
    Canvas,
    Pointer,
    WindowsControl,
    bindings,
    practice_image,
)
from airgesture.gestures import Motion, Pose, classify
from airgesture.sources import Frame, frames

TOGGLES = {"h": "help", "d": "show_depth", "l": "landmarks", "t": "trail", "s": "stats"}
SHORTCUTS = ("Q quit | C capture | R record | X reset", "H help | D depth | L landmarks | T trail | S stats")
WHITE, GREEN, AMBER, RED = (255, 255, 255), (120, 235, 130), (60, 190, 255), (90, 90, 255)


def parse_args(argv=None):
    settings = argparse.ArgumentParser(add_help=False)
    settings.add_argument("--config", type=Path, help="YAML hand tracking settings or their directory")
    config = settings.parse_known_args(argv)[0].config
    parser = argparse.ArgumentParser(
        description=__doc__,
        parents=[settings],
        epilog=f"Window keys: {' | '.join(SHORTCUTS)}. With --control, hold F8 to act; the focused application"
        f" receives F8 too. Default bindings: {', '.join(map(': '.join, DEFAULT_BINDINGS.items()))}."
        " Touch thumb to index with the other fingers folded to click. Make an L to drag.",
    )
    parser.add_argument(
        "--mode", choices=("basic", "depth", "stereo", "realsense"), default="basic", help="Depth source"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam number")
    parser.add_argument("--left-camera", type=int, default=0, help="Stereo webcam number")
    parser.add_argument("--right-camera", type=int, default=1, help="Stereo webcam number")
    parser.add_argument("--calibration", type=Path, help="Stereo calibration YAML")
    parser.add_argument("--video", type=Path, help="Replay a video instead of a webcam")
    parser.add_argument("--width", type=int, default=640, help="Requested camera width")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera frame rate")
    parser.add_argument("--lite", action="store_true", help="Use the lighter MediaPipe Hands model")
    parser.add_argument("--max-hands", type=int, choices=(1, 2), default=2, help="Hands to track")
    parser.add_argument("--detection-confidence", type=float, default=0.7, help="Above 0, up to 1")
    parser.add_argument("--tracking-confidence", type=float, default=0.5, help="Above 0, up to 1")
    parser.add_argument(
        "--smoothing", choices=("exponential", "kalman", "none"), default="exponential", help="Pointer filter"
    )
    parser.add_argument("--hand", choices=("Left", "Right"), help="Choose the pointer hand")
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument("--drag", action="store_true", help="Move blocks in the preview")
    tools.add_argument(
        "--image", type=Path, nargs="?", const=True, help="Pan this image, or a practice image without a path"
    )
    tools.add_argument("--control", action="store_true", help="Hold F8: move with the index tip, pinch to click, L to drag")
    parser.add_argument("--bindings", type=Path, help="Replace Windows pose bindings with YAML")
    parser.add_argument("--show-depth", action="store_true", help="Start with depth shown (key D)")
    parser.add_argument("--record", action="store_true", help="Record the annotated view to a new MP4")
    parser.add_argument("--headless", action="store_true", help="Process without a window")
    parser.add_argument("--frames", type=int, help="Stop after this many frames")
    if config:
        path = config / "main_config.yaml" if config.is_dir() else config
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("hand_tracking"), dict):
            parser.error("Expected a hand_tracking mapping in the configuration")
        tracking = data["hand_tracking"]
        kinds = {
            "max_hands": int,
            "model_complexity": int,
            "detection_confidence": (int, float),
            "tracking_confidence": (int, float),
        }
        chosen = {key: tracking[key] for key in kinds if key in tracking}
        for key, value in chosen.items():
            if isinstance(value, bool) or not isinstance(value, kinds[key]):
                parser.error(f"{path}: {key} cannot be {value!r}")
        complexity = chosen.pop("model_complexity", 1)
        if complexity not in (0, 1):
            parser.error(f"{path}: model_complexity must be 0 or 1")
        parser.set_defaults(lite=complexity == 0, **chosen)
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


def label(view: np.ndarray, text: str, x: int, y: int, color=WHITE) -> int:
    """Draw text on a darkened box, sized for the frame and moved inside it. Return the next line's y."""
    height, width = view.shape[:2]
    scale = max(0.4, height / 960)
    pad = round(12 * scale)
    w, h = cv2.getTextSize(text, FONT, scale, 1)[0]
    if w > width - 2 * pad:
        scale *= (width - 2 * pad) / w
        w, h = cv2.getTextSize(text, FONT, scale, 1)[0]
    x = max(0, min(x, width - w - 2 * pad))
    y = max(0, min(y, height - h - 2 * pad))
    box = view[y : y + h + 2 * pad, x : x + w + 2 * pad]
    box //= 3
    cv2.putText(view, text, (x + pad, y + h + pad), FONT, scale, color, round(scale + 0.6), cv2.LINE_AA)
    return y + h + 2 * pad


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
        self.help = False
        self.show_depth = args.show_depth or args.mode != "basic"
        self.image = None
        if args.image is True:
            self.image = practice_image()
        elif args.image:
            # OpenCV cannot open non-ASCII paths on Windows.
            self.image = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
            if self.image is None:
                raise ValueError(f"Could not read image: {args.image}")
        self.control = WindowsControl(bindings(args.bindings)) if args.control else None
        self.counts = Counter()
        self.times: deque[float] = deque(maxlen=30)
        self.notice = "", 0.0
        self.reset()

    def reset(self):
        self.motions: dict[str, Motion] = {}
        self.recent: dict[str, tuple[str, float]] = {}
        self.pointer = Pointer(self.args.smoothing)
        self.owner = None
        self.canvas = None
        if self.control:
            self.control.observe(None, None, None, None, time.monotonic(), "reset")

    def say(self, text: str):
        print(text)
        self.notice = text, time.monotonic()

    def render(self, frame: Frame, hands: list[tuple[str, np.ndarray]]) -> np.ndarray:
        view = frame.color.copy()
        width, height = size = view.shape[1::-1]
        now = frame.timestamp
        labels = Counter(side for side, _ in hands)
        for side in list(self.motions):
            if labels[side] != 1:
                del self.motions[side]
                self.recent.pop(side, None)
        found: list[tuple[str, np.ndarray, Pose]] = []
        for side, points in hands:
            # MediaPipe normalizes Y by image height, X and Z by width.
            scaled = points * (1, height / width, 1)
            pose = classify(scaled)
            found.append((side, points, pose))
            self.counts[pose.name] += 1
            if labels[side] == 1:
                if side not in self.motions:
                    self.motions[side] = Motion(height / width)
                event = self.motions[side].update(scaled, pose, now)
                if event:
                    self.recent[side] = (event, now)
                    self.counts[event] += 1

        wanted = [hand for hand in found if self.args.hand in (None, hand[0])]
        side = points = pose = None
        which = f"{self.args.hand} hand" if self.args.hand else "hand"
        problem = f"no {which}"
        if len(wanted) > 1:
            problem = f"two {which}s" if self.args.hand else "two hands, choose with --hand"
        if len(wanted) == 1 and wanted[0][2].name != "unknown":
            side, points, pose = wanted[0]
            problem = ""
        if side != self.owner or (side is not None and now - self.pointer.last_time > 0.25):
            self.owner = side
            self.pointer = Pointer(self.args.smoothing)
            if self.canvas:
                self.canvas.release()
        point = self.pointer.update(points[8], size, now) if points is not None else None
        spot = self.pointer.trail[-1] if point else None

        choosing = self.image is not None or self.args.drag or self.control
        status, color, progress = problem if choosing or not hands else "", AMBER, 0.0
        if self.image is not None or self.args.drag:
            if self.canvas is None:
                self.canvas = Canvas(size, self.image)
            grab = pose is not None and pose.name in ("directional_pointing", "l_shape_pointing")
            view = self.canvas.render(view, spot, grab)
            if not problem:
                status, color = "Join index and middle, or make an L, to grab", WHITE
            if self.canvas.anchor is not None:
                held = self.canvas.selected
                status, color = "SLIDE ONTO A BLOCK" if held is None else f"HOLDING BLOCK {held + 1}", GREEN
                if self.image is not None:
                    status = "PANNING"
        if self.show_depth and frame.depth is not None:
            # Warm is near, as on the landmarks. Black was not measured.
            near = 255 - np.clip(frame.depth * (255 / 2000), 0, 255)
            heat = cv2.applyColorMap(near.astype(np.uint8), cv2.COLORMAP_TURBO)
            heat[frame.depth <= 0] = 0
            w, h = width // 3, height // 3
            view[:h, width - w :] = cv2.resize(heat, (w, h))
        if self.control:
            stopped = self.control.stopped(problem)
            self.control.observe(side, pose, point, size, now, problem)
            live, status = self.control.status
            progress = self.control.count / self.control.confirmation_frames
            if live and problem:  # The worker has not seen this frame yet.
                live, status, progress = False, stopped, 0
            color = GREEN if live else AMBER
            first, last = (tuple(round(edge * length) for length in size) for edge in (ZONE, 1 - ZONE))
            cv2.rectangle(view, first, last, color, 1)

        if self.landmarks:
            for _, points, _ in found:
                draw_hand(view, points, self.show_depth)
        if spot:
            if self.trail and len(self.pointer.trail) > 1:
                cv2.polylines(view, [np.array(self.pointer.trail, dtype=np.int32)], False, (255, 175, 40), 2)
            cv2.drawMarker(view, spot, (0, 245, 255), cv2.MARKER_CROSS, 20, 2)
        for side, points, pose in found:
            name = pose.name if pose.pointing in pose.name else f"{pose.name} {pose.pointing}"
            name = name.replace("_", " ").replace("l shape", "L shape")
            text = f"{side} {name} ({sum(pose.fingers)})"
            x, y = (points[0, :2] * size).astype(int)
            y = label(view, text, x, min(y, height * 3 // 4))
            if self.show_depth:
                y = label(view, depth_text(points, frame.depth), x, y)
            if side in self.recent and now - self.recent[side][1] < 1:
                label(view, self.recent[side][0].replace("_", " "), x, y, GREEN)

        self.times.append(time.monotonic())
        if self.stats and not self.help:
            rate = (len(self.times) - 1) / max(self.times[-1] - self.times[0], 0.001)
            label(view, f"{rate:.0f} fps | H help | {SHORTCUTS[0]}", 0, height)
        top = label(view, status, 0, 0, color) if status else 0
        if progress:
            cv2.rectangle(view, (0, top), (round(width * min(progress, 1)), top + 3), color, -1)
        if self.help:
            mapping = self.control.mapping if self.control else dict.fromkeys(sorted(POSES), "")
            rows = [*SHORTCUTS, *(" > ".join(filter(None, item)) for item in mapping.items())]
            while rows:
                below = label(view, rows.pop(0), 0, top)
                if len(rows) > 1 and below + 2 * (below - top) > height:
                    rows = [f"+{len(rows)} more"]
                top = below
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
        stack.callback(lambda: writer and writer.release())
        if not args.headless:
            stack.callback(cv2.destroyAllWindows)
            print(" | ".join(SHORTCUTS))
        if preview.control:
            stack.callback(preview.control.close)
            preview.control.worker.start()
            print("Hold F8 to send input. The focused application receives F8 too.")
            if not args.bindings:
                print("Move with your index tip. Pinch thumb to index to click. Make an L to drag.")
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
            if record and writer is None:
                path = filename("mp4")
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), frame.fps, view.shape[1::-1])
                began, written = frame.timestamp, 0
                if writer.isOpened():
                    print(f"Recording {path}")
                elif args.headless:
                    raise OSError(f"Could not open recording: {path}")
                else:
                    record, writer = False, None
                    preview.say(f"Could not open recording: {path}")
            if writer:
                # Tracking can be slower than the camera; repeat or skip frames to keep real time.
                due = round((frame.timestamp - began) * frame.fps) + 1
                for _ in range(min(due - written, 30)):
                    writer.write(view)
                written = due
            if not args.headless:
                # Notes to the operator stay out of the recording.
                height, width = view.shape[:2]
                if writer:
                    minutes, seconds = divmod(int(frame.timestamp - began), 60)
                    label(view, f"REC {minutes}:{seconds:02}", width, 0, RED)
                if time.monotonic() - preview.notice[1] < 2:
                    label(view, preview.notice[0], 0, height * 7 // 8)
                cv2.imshow("AirGesture", view)
                delay = (
                    max(1, round(1000 * (count / frame.fps - (time.monotonic() - started))))
                    if args.video
                    else 1
                )
                key = chr(cv2.waitKey(delay) & 0xFF).lower()
                closed = cv2.getWindowProperty("AirGesture", cv2.WND_PROP_VISIBLE) < 1
                # An open palm sends Escape by default, and this window may have the focus.
                if closed or key == "q" or (key == "\x1b" and not preview.control):
                    break
                if key in TOGGLES:
                    setattr(preview, TOGGLES[key], not getattr(preview, TOGGLES[key]))
                elif key == "x":
                    preview.reset()
                elif key == "c":
                    try:
                        preview.say(f"Saved {screenshot(view)}")
                    except (OSError, cv2.error) as error:
                        preview.say(str(error))
                elif key == "r":
                    record = not record
                    if writer:
                        writer.release()
                        writer = None
                        preview.say("Recording stopped")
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
