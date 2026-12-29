"""One smoothed pointer for the preview, drag/pan tools and optional Windows input."""

from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

from .gestures import COUNTS, Pose


class Pointer:
    def __init__(self, smoothing: str):
        self.smoothing = smoothing
        self.trail: deque[tuple[int, int]] = deque(maxlen=30)
        self.position = None
        self.filter = None
        self.last_time = 0.0

    def update(self, tip: np.ndarray, size: tuple[int, int], now: float) -> tuple[int, int]:
        maximum = np.array(size) - 1
        target = np.clip((tip[:2] - 0.15) / 0.7, 0, 1) * maximum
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
            self.position += (target - self.position) * (1 - 0.7 ** (30 * dt))
        else:
            self.position = target
        point = tuple(map(int, np.clip(self.position.round(), 0, maximum)))
        self.trail.append(point)
        return point


class Canvas:
    def __init__(self, size: tuple[int, int], image: np.ndarray | None):
        self.size = np.array(size)
        self.image = image
        self.anchor = None
        self.selected = None
        if image is not None:
            scale = max(self.size / image.shape[1::-1])
            if scale >= 1:
                self.image = cv2.resize(image, None, fx=scale * 2, fy=scale * 2)
            self.limit = np.array(self.image.shape[1::-1]) - self.size
            self.offset = self.limit // 2
        else:
            self.side = max(1, min(size) // 6)
            self.blocks = [np.array([x * size[0] // 4, size[1] // 2]) - self.side // 2 for x in (1, 2, 3)]

    def release(self):
        self.anchor = self.selected = None

    def render(self, frame: np.ndarray, point: tuple[int, int] | None, grab: bool) -> np.ndarray:
        if point is None or not grab:
            self.release()
        elif self.anchor is None:
            self.anchor = np.array(point)
            if self.image is None:
                for i, origin in enumerate(self.blocks):
                    if np.all(origin <= point) and np.all(point < origin + self.side):
                        self.selected = i
                        break
        else:
            delta = point - self.anchor
            if self.image is not None:
                self.offset = np.clip(self.offset - delta, 0, self.limit)
            elif self.selected is not None:
                i = self.selected
                self.blocks[i] = np.clip(self.blocks[i] + delta, 0, self.size - self.side)
            self.anchor = np.array(point)

        if self.image is not None:
            x, y = self.offset
            w, h = self.size
            return self.image[y : y + h, x : x + w].copy()
        for i, origin in enumerate(self.blocks):
            color = ((234, 148, 57), (89, 182, 89), (87, 102, 231))[i]
            cv2.rectangle(frame, tuple(origin), tuple(origin + self.side - 1), color, -1)
            if i == self.selected:
                cv2.rectangle(frame, tuple(origin), tuple(origin + self.side - 1), (255, 255, 255), 3)
        return frame


DEFAULT_BINDINGS = {
    "pointing": "move",
    "l_shape_pointing": "drag",
    "directional_pointing": "click",
    "peace_sign": "right_click",
    "thumbs_up": "scroll_up",
    "thumbs_down": "scroll_down",
    "fist": "space",
    "ok_sign": "enter",
    "open_palm": "escape",
}
KEYS = {
    "space": 0x20,
    "enter": 0x0D,
    "escape": 0x1B,
    "page_up": 0x21,
    "page_down": 0x22,
    **{f"f{i}": 0x6F + i for i in range(1, 6)},
}


def bindings(path: Path | None) -> dict[str, str]:
    if path is None:
        return DEFAULT_BINDINGS
    mapping = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Bindings must map static poses to actions")
    poses = set(DEFAULT_BINDINGS) | {"thumbs_out", *COUNTS[1:]}
    actions = set(DEFAULT_BINDINGS.values()) | set(KEYS) | {"double_click"}
    for pose, action in mapping.items():
        if pose not in poses or not isinstance(action, str) or action not in actions:
            raise ValueError(f"Unknown pose or action: {pose} -> {action}")
    return mapping


class WindowsControl:
    def __init__(self, mapping: dict[str, str]):
        import win32api
        import win32con

        self.api = win32api
        self.codes = win32con
        self.mapping = mapping
        self.dragging = False
        self.previous = None
        self.stable = 0

    def release(self):
        if self.dragging:
            self.api.mouse_event(self.codes.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            self.dragging = False
        self.previous = None
        self.stable = 0

    def update(self, pose: Pose | None, point: tuple[int, int] | None, size: tuple[int, int]) -> bool:
        api, codes = self.api, self.codes
        if pose is None or point is None or not (api.GetAsyncKeyState(codes.VK_F8) & 0x8000):
            self.release()
            return False
        action = self.mapping.get(pose.name)
        if action is None and any(pose.fingers):
            action = self.mapping.get(COUNTS[sum(pose.fingers)])
        if action != self.previous:
            self.release()
            self.previous = action
        self.stable += 1
        if action in ("move", "drag", "click", "right_click", "double_click"):
            screen = np.array([api.GetSystemMetrics(0), api.GetSystemMetrics(1)])
            xy = np.rint(np.array(point) / (np.array(size) - 1) * (screen - 1))
            api.SetCursorPos(tuple(map(int, xy)))
        if self.stable != 3:
            return True
        if action == "drag":
            api.mouse_event(codes.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            self.dragging = True
        elif action in ("click", "double_click", "right_click"):
            down, up = (
                (codes.MOUSEEVENTF_RIGHTDOWN, codes.MOUSEEVENTF_RIGHTUP)
                if action == "right_click"
                else (codes.MOUSEEVENTF_LEFTDOWN, codes.MOUSEEVENTF_LEFTUP)
            )
            for _ in range(2 if action == "double_click" else 1):
                api.mouse_event(down, 0, 0, 0, 0)
                api.mouse_event(up, 0, 0, 0, 0)
        elif action in ("scroll_up", "scroll_down"):
            api.mouse_event(codes.MOUSEEVENTF_WHEEL, 0, 0, 360 if action == "scroll_up" else -360, 0)
        elif action in KEYS:
            api.keybd_event(KEYS[action], 0, 0, 0)
            api.keybd_event(KEYS[action], 0, codes.KEYEVENTF_KEYUP, 0)
        return True
