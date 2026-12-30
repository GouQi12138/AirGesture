"""One smoothed pointer for the preview, drag/pan tools and optional Windows input."""

from collections import deque
import ctypes
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import yaml

from .gestures import COUNTS, Pose

FONT = cv2.FONT_HERSHEY_SIMPLEX


class Pointer:
    def __init__(self, smoothing: str):
        self.smoothing = smoothing
        self.trail: deque[tuple[int, int]] = deque(maxlen=30)
        self.position = None
        self.filter = None
        self.last_time = 0.0

    def update(self, tip: np.ndarray, size: tuple[int, int], now: float) -> tuple[float, float]:
        maximum = np.array(size) - 1
        target = np.clip(tip[:2], 0, 1) * maximum
        dt = now - self.last_time
        self.last_time = now
        if self.position is None or dt > 0.25:
            self.trail.clear()
            self.position = target
            if self.smoothing == "kalman":
                k = cv2.KalmanFilter(4, 2)
                k.measurementMatrix = np.eye(2, 4, dtype=np.float32)
                k.processNoiseCov = np.diag([1, 1, 500, 500]).astype(np.float32)
                k.measurementNoiseCov = np.eye(2, dtype=np.float32) * 12
                k.errorCovPost = np.eye(4, dtype=np.float32) * 100
                k.statePost = np.array([*target, 0, 0], dtype=np.float32).reshape(4, 1)
                self.filter = k
        elif self.filter is not None:
            transition = np.eye(4, dtype=np.float32)
            transition[0, 2] = transition[1, 3] = dt
            self.filter.transitionMatrix = transition
            self.filter.predict()
            self.position = self.filter.correct(target.astype(np.float32))[:2, 0]
        elif self.smoothing == "exponential":
            # Smooth small corrections more than deliberate travel across the screen.
            distance = np.linalg.norm((target - self.position) / maximum)
            if distance > 0.002:
                retention = 0.88 if distance < 0.03 else 0.65
                self.position = self.position + (target - self.position) * (1 - retention ** (30 * dt))
        else:
            self.position = target
        # Only drawing is limited to whole preview pixels; the desktop is finer than the camera.
        point = np.clip(self.position, 0, maximum)
        self.trail.append(tuple(map(int, point.round())))
        return tuple(point)


def practice_image() -> np.ndarray:
    """Numbered tiles whose color changes with their position."""
    image = np.zeros((1440, 1920, 3), np.uint8)
    for y in range(9):
        for x in range(12):
            corner = np.array([x, y]) * 160
            color = (60 + 12 * x, 110, 60 + 16 * y)
            cv2.rectangle(image, tuple(corner + 4), tuple(corner + 155), color, -1)
            name = f"{'ABCDEFGHI'[y]}{x + 1}"
            cv2.putText(image, name, tuple(corner + (45, 95)), FONT, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return image


class Canvas:
    def __init__(self, size: tuple[int, int], image: np.ndarray | None):
        self.size = np.array(size)
        self.image = image
        self.release()
        if image is not None:
            scale = max(2 * self.size / image.shape[1::-1])
            if scale > 1:
                self.image = cv2.resize(image, None, fx=scale, fy=scale)
            self.limit = np.array(self.image.shape[1::-1]) - self.size
            self.offset = self.limit // 2
        else:
            self.side = max(1, min(size) // 6)
            self.blocks = [np.array([x * size[0] // 4, size[1] // 2]) - self.side // 2 for x in (1, 2, 3)]

    def release(self):
        self.anchor = self.selected = None
        self.missed = False

    def render(self, frame: np.ndarray, point: tuple[int, int] | None, grab: bool) -> np.ndarray:
        if point is None or (not grab and (self.anchor is None or self.missed)):
            self.release()
        else:
            # Hold still for one frame without the grab pose; the classifier may only have flickered.
            if grab and self.anchor is not None:
                delta = point - self.anchor
                if self.image is not None:
                    self.offset = np.clip(self.offset - delta, 0, self.limit)
                elif self.selected is not None:
                    i = self.selected
                    self.blocks[i] = np.clip(self.blocks[i] + delta, 0, self.size - self.side)
            self.anchor = np.array(point)
            self.missed = not grab
            if grab and self.image is None and self.selected is None:
                for i, origin in enumerate(self.blocks):
                    if np.all(origin <= point) and np.all(point < origin + self.side):
                        self.selected = i
                        break

        if self.image is not None:
            x, y = self.offset
            w, h = self.size
            return cv2.addWeighted(self.image[y : y + h, x : x + w], 0.7, frame, 0.3, 0)
        for i in sorted(range(3), key=lambda i: i == self.selected):
            origin = self.blocks[i]
            color = ((234, 148, 57), (89, 182, 89), (87, 102, 231))[i]
            corner = tuple(origin + self.side - 1)
            cv2.rectangle(frame, tuple(origin), corner, color, -1)
            if i == self.selected:
                cv2.rectangle(frame, tuple(origin), corner, (255, 255, 255), 3)
            text = tuple(origin + (self.side // 8, self.side * 7 // 8))
            cv2.putText(frame, str(i + 1), text, FONT, self.side / 80, (255, 255, 255), 2, cv2.LINE_AA)
        return frame


DEFAULT_BINDINGS = {"fingertip": "move", "pinch": "click", "l_shape_pointing": "drag"}
POSES = {
    "pointing", "directional_pointing", "l_shape_pointing", "pinch", "peace_sign",
    "thumbs_up", "thumbs_down", "thumbs_out", "fist", "ok_sign", "open_palm", *COUNTS[1:],
}
KEYS = {
    "space": 0x20,
    "enter": 0x0D,
    "escape": 0x1B,
    "page_up": 0x21,
    "page_down": 0x22,
    **{f"f{i}": 0x6F + i for i in range(1, 6)},
}
CLICKS = {
    "click": ("LEFTDOWN", "LEFTUP"),
    "double_click": ("LEFTDOWN", "LEFTUP") * 2,
    "right_click": ("RIGHTDOWN", "RIGHTUP"),
}
SCROLLS = {"scroll_up": 120, "scroll_down": -120}
ZONE = 0.15  # Share of the frame on each side that the hand need not reach to cross the desktop.


def bindings(path: Path | None) -> dict[str, str]:
    if path is None:
        return DEFAULT_BINDINGS
    mapping = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Bindings must map static poses to actions")
    actions = {"move", "drag", *CLICKS, *SCROLLS, *KEYS}
    for pose, action in mapping.items():
        if pose == "fingertip" and action == "move":
            continue
        if pose not in POSES or not isinstance(action, str) or action not in actions:
            raise ValueError(f"Unknown pose or action: {pose} -> {action}")
    return mapping


class WindowsControl:
    """Turn poses into Windows input while F8 is held.

    Only consecutive observations confirm an action. One worker sends everything,
    so releasing F8 also ends a drag while the camera is blocked.
    """

    def __init__(self, mapping: dict[str, str]):
        import win32api
        import win32con

        self.api = win32api
        self.codes = win32con
        self.mapping = mapping
        # The newest camera frame. Its epoch counts interruptions, so a missed frame cannot hide one.
        self.frame = 0, 0, "", None, None, None, None, 0.0
        self.seq = self.epoch = 0
        self.since = None
        self.dragging = False
        self.aim = deque(maxlen=4)
        self.blocked = ""
        self.scrolled = 0.0
        self.closed = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self._pause("PAUSED: hold F8")

    def observe(self, hand, pose: Pose | None, point, size: tuple[int, int], now: float, problem: str):
        """Offer the newest camera frame. Without a pose, problem says why."""
        seq, epoch, reason, previous, *_, seen = self.frame
        interruption = ""
        if pose is None:
            interruption = problem
        elif previous not in (None, hand):
            interruption = "hand changed"
        elif now - seen > 0.25:
            interruption = "no recent camera frame"
        if interruption:
            epoch, reason = epoch + 1, interruption
        self.frame = seq + 1, epoch, reason, hand, pose, point, size, now

    def close(self):
        self.closed.set()
        self.worker.join(1)

    def _run(self):
        try:
            # Address physical pixels on every monitor; the preview window keeps its own scaling.
            ctypes.WinDLL("user32").SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
            while not self.closed.wait(0.01):
                self.step(time.monotonic())
        finally:
            self._pause("STOPPED")

    def _drop(self):
        if self.dragging:
            self.dragging = False
            self.api.mouse_event(self.codes.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def _pause(self, status: str):
        """Release the button and forget the pose."""
        self._drop()
        self.pose = self.active = self.action = self.doubt = None
        self.count = 0
        self.status = False, status  # Is input live, and what to show.

    def stopped(self, reason: str) -> str:
        return f"DRAG STOPPED ({reason}): release F8" if self.dragging else f"WAITING: {reason}"

    def _interrupt(self, reason: str):
        """After an interrupted drag, wait for a new F8 press instead of grabbing something else."""
        status = self.stopped(reason)
        if self.dragging:
            self.blocked = status
        # A tracking gap is neither new movement nor evidence that a pinch opened.
        while len(self.aim) > 1:
            self.aim.popleft()
        click = self.action if self.action in CLICKS else None
        self._pause(self.blocked or status)
        self.action = click

    def step(self, now: float):
        """Check F8, then act at most once, on the newest camera frame."""
        if not self.api.GetAsyncKeyState(self.codes.VK_F8) & 0x8000:
            self.since, self.blocked = None, ""
            self.aim.clear()
            self._pause("PAUSED: hold F8")
            return
        if self.since is None:
            self.since = now
        seq, epoch, reason, _, pose, point, size, seen = self.frame
        if now - seen > 0.25:
            self._interrupt("no recent camera frame")
            return
        fresh = seq != self.seq and seen >= self.since
        if fresh and epoch != self.epoch:
            self._interrupt(reason)
        if self.dragging and self.doubt and now - self.doubt > 0.15:
            # Alternating poses never last three frames; do not hold the button for them.
            self._drop()
            self.active = self.action = None
        if fresh:
            if seq != self.seq + 1:
                self.count = 0  # Not consecutive: the worker missed a frame.
            self.seq, self.epoch = seq, epoch
            if pose is not None and not self.blocked:
                try:
                    self._act(pose, point, size, now)
                except self.api.error:
                    self.blocked = "WINDOWS REFUSED INPUT: release F8"
                    self._pause(self.blocked)

    @property
    def confirmation_frames(self) -> int:
        return 2 if self.pose == ("pinch", "click") else 3

    def _act(self, pose: Pose, point: tuple[float, float], size: tuple[int, int], now: float):
        api, codes = self.api, self.codes
        action = self.mapping.get(pose.name)
        if action is None and any(pose.fingers):
            action = self.mapping.get(COUNTS[sum(pose.fingers)])
        name = pose.name
        if action is None and "fingertip" in self.mapping:
            # Keep following the tip when the other fingers change classification.
            name, action = "fingertip", "move"
        shown = name, action
        self.count = self.count + 1 if shown == self.pose else 1
        self.pose = shown
        started = False
        if self.count == self.confirmation_frames and shown != self.active:
            started = action != self.action
            if started:
                self._drop()
            self.active, self.action = shown, action
        if shown != self.active:
            self.doubt = self.doubt or now
            self.status = True, f"LIVE: {name}?"
            return
        self.doubt = None
        self.status = True, f"LIVE: {name} > {action or 'no action'}"
        if action in ("drag", *CLICKS) and started and not self.aim:
            self._move(point, size)
        if started and action == "drag":
            self.dragging = True
            api.mouse_event(codes.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        elif started and action in CLICKS:
            if name == "pinch" and len(self.aim) > 1:
                # Both fingers move while closing. Rewind the last three movement frames.
                api.SetCursorPos(self.aim[0])
                while len(self.aim) > 1:
                    self.aim.pop()
            for event in CLICKS[action]:
                api.mouse_event(getattr(codes, f"MOUSEEVENTF_{event}"), 0, 0, 0, 0)
        elif started and action in KEYS:
            api.keybd_event(KEYS[action], 0, 0, 0)
            api.keybd_event(KEYS[action], 0, codes.KEYEVENTF_KEYUP, 0)
        elif action in SCROLLS and (started or now - self.scrolled >= 0.18):
            self.scrolled = now
            api.mouse_event(codes.MOUSEEVENTF_WHEEL, 0, 0, SCROLLS[action], 0)
        if action in ("move", "drag"):
            self._move(point, size)

    def _move(self, point: tuple[float, float], size: tuple[int, int]):
        left, top, width, height = (self.api.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        x, y = np.clip((np.array(point) / (np.array(size) - 1) - ZONE) / (1 - 2 * ZONE), 0, 1)
        position = left + round(x * (width - 1)), top + round(y * (height - 1))
        self.api.SetCursorPos(position)
        self.aim.append(position)
