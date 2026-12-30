"""Pose and motion recognition on mirrored MediaPipe hand landmarks."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


COUNTS = ("number_zero", "number_one", "number_two", "number_three", "number_four", "number_five")


@dataclass(frozen=True)
class Pose:
    name: str
    fingers: tuple[bool, ...]
    orientation: str
    pointing: str = ""


def direction(vector: np.ndarray) -> str:
    axis = int(np.argmax(np.abs(vector)))
    return (("left", "right"), ("up", "down"), ("forward", "backward"))[axis][int(vector[axis] > 0)]


def classify(points: np.ndarray) -> Pose:
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("Expected 21 finite XYZ hand landmarks")
    wrist = points[0]
    palm = np.linalg.norm(points[9] - wrist)
    if palm < 1e-6:
        return Pose("unknown", (False,) * 5, "unknown")

    # A folded finger can have straight joints but point back toward the wrist.
    joints = points[5:].reshape(4, 4, 3)
    length = np.linalg.norm(np.diff(joints, axis=1), axis=2).sum(axis=1)
    reach = np.linalg.norm(joints[:, 3] - joints[:, 0], axis=1)
    radii = np.linalg.norm(joints - wrist, axis=2)
    away = (radii[:, 1] > radii[:, 0]) & (radii[:, 3] > radii[:, 1])
    extended = (reach > 0.9 * length) & away
    thumb = np.linalg.norm(points[4] - wrist) > 1.5 * np.linalg.norm(points[2] - wrist)
    fingers = (bool(thumb), *map(bool, extended))
    index, middle, ring, pinky = extended
    pointing = ""

    tip_gap = np.linalg.norm(points[4] - points[8]) / palm
    if middle and ring and pinky and tip_gap < 0.35:
        name = "ok_sign"
    elif not (middle or ring or pinky) and tip_gap < 0.30 and radii[0, 3] > 1.1 * palm:
        # A fist can also put the fingertips together, but the index folds back into the palm.
        name = "pinch"
    elif all(extended):
        name = "open_palm"
    elif index and middle and not (ring or pinky or thumb):
        if np.linalg.norm(points[8] - points[12]) >= 0.2 * np.linalg.norm(points[12] - wrist):
            name = "peace_sign"
        else:
            name = "directional_pointing"
            pointing = direction(points[8] - points[5])
    elif index and not (middle or ring or pinky):
        pointing = direction(points[8] - points[5])
        # A thumb lying along the index finger is still pointing, not an L.
        a, b = points[4, :2] - points[2, :2], points[8, :2] - points[5, :2]
        apart = a @ b < math.cos(math.radians(20)) * np.linalg.norm(a) * np.linalg.norm(b)
        name = "l_shape_pointing" if thumb and apart else "pointing"
    elif thumb and not any(extended):
        pointing = direction(points[4] - points[2])
        name = f"thumbs_{pointing}" if pointing in ("up", "down") else "thumbs_out"
    elif not any(fingers):
        name = "fist"
    else:
        name = COUNTS[sum(fingers)]
    return Pose(name, fingers, direction(points[9] - wrist), pointing)


@dataclass(frozen=True)
class Sample:
    time: float
    pose: str
    center: np.ndarray
    palm: np.ndarray


class Motion:
    """Keep a separate, bounded trajectory for each continuously visible hand."""

    def __init__(self, height: float = 1):
        self.samples: deque[Sample] = deque(maxlen=120)
        self.cooldown_until = 0.0
        # Points use the frame width as their unit; travel is a share of the side it runs along.
        self.travel = 0.15 * np.array([1, height])

    def update(self, points: np.ndarray, pose: Pose, now: float) -> str | None:
        history = self.samples
        if pose.name == "unknown" or (history and now - history[-1].time > 0.25):
            history.clear()
        if pose.name == "unknown" or now < self.cooldown_until:
            return None
        while history and now - history[0].time > 1.2:
            history.popleft()
        center = points[[0, 5, 9, 13, 17], :2].mean(axis=0)
        history.append(Sample(now, pose.name, center, points[9, :2] - points[0, :2]))
        if len(history) < 5 or now - history[0].time < 0.15:
            return None

        event = self._match()
        if event:
            history.clear()
            self.cooldown_until = now + 0.3
        return event

    def _match(self) -> str | None:
        frames = list(self.samples)
        end = frames[-1]
        path = np.array([f.center for f in frames])
        if end.pose == "open_palm" and frames[-2].pose == "open_palm":
            if any(a.pose == b.pose == "fist" for a, b in zip(frames, frames[1:])):
                return "fist_to_open_palm"
            # Only a palm turning in place: changing pose tilts it too, and a wave swings the whole arm.
            start = max((i + 1 for i, f in enumerate(frames) if f.pose != "open_palm"), default=0)
            palms = np.array([f.palm for f in frames[start:]])
            angles = np.unwrap(np.arctan2(palms[:, 1], palms[:, 0]))
            turn = angles[-1] - angles[0]
            if (
                len(palms) >= 5
                and np.ptp(path[start:], axis=0).max() < 2 * np.linalg.norm(palms[-1])
                and abs(turn) >= math.pi / 3
                and abs(turn) >= 0.75 * np.abs(np.diff(angles)).sum()
            ):
                return "palm_rotation_" + ("clockwise" if turn > 0 else "counterclockwise")

        span = np.ptp(path, axis=0)
        axis = int(span.argmax())
        travel = self.travel[axis]
        if span[axis] < travel or span[1 - axis] > 0.6 * span[axis]:
            return None
        positions = path[:, axis]
        if end.pose == "open_palm":
            # Count traversals between opposite edges, not jitter around the midpoint.
            edge = (positions - positions.min()) / span[axis]
            sides = edge[(edge < 0.2) | (edge > 0.8)] > 0.5
            if np.count_nonzero(sides[1:] != sides[:-1]) >= 2:
                return "hand_wave_horizontal" if axis == 0 else "hand_wave_vertical"

        # Defer a swipe until the hand stops: a reversal can still form a wave.
        tail = [f for f in frames if end.time - f.time <= 0.12]
        delta = path[-1] - path[0]
        if (
            len(tail) >= 2
            and end.time - tail[0].time >= 0.06
            and max(np.linalg.norm(f.center - end.center) for f in tail) < travel / 6
            and abs(delta[axis]) >= travel
            and abs(delta[axis]) >= 0.8 * np.abs(np.diff(positions)).sum()
        ):
            return "swipe_" + direction(delta)
        return None
