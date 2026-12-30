from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from airgesture.control import POSES
from airgesture.gestures import Motion, classify
from airgesture.sources import Frame
from main import Preview, label, parse_args, run


# The same 21-point inputs used to compare the demo ZIP and the three Git versions.
PALM = np.array(
    [
        [0.5, 0.8, 0],
        [0.4, 0.75, 0.02],
        [0.35, 0.7, 0.04],
        [0.32, 0.65, 0.06],
        [0.3, 0.6, 0.08],
        [0.45, 0.65, 0.01],
        [0.45, 0.5, 0.02],
        [0.45, 0.35, 0.03],
        [0.45, 0.2, 0.04],
        [0.5, 0.65, 0.01],
        [0.5, 0.45, 0.02],
        [0.5, 0.25, 0.03],
        [0.5, 0.1, 0.04],
        [0.55, 0.65, 0.01],
        [0.55, 0.5, 0.02],
        [0.55, 0.35, 0.03],
        [0.55, 0.2, 0.04],
        [0.6, 0.65, 0.01],
        [0.6, 0.55, 0.02],
        [0.6, 0.45, 0.03],
        [0.6, 0.35, 0.04],
    ]
)
POINT = PALM.copy()
POINT[1:5] = [[0.45, 0.78, 0.02], [0.42, 0.76, 0.04], [0.41, 0.75, 0.06], [0.40, 0.74, 0.08]]
POINT[9:] = [
    [0.5, 0.65, 0.01],
    [0.48, 0.7, 0.02],
    [0.46, 0.72, 0.03],
    [0.44, 0.73, 0.04],
    [0.55, 0.65, 0.01],
    [0.52, 0.7, 0.02],
    [0.5, 0.72, 0.03],
    [0.48, 0.73, 0.04],
    [0.6, 0.65, 0.01],
    [0.57, 0.7, 0.02],
    [0.55, 0.72, 0.03],
    [0.53, 0.73, 0.04],
]
PEACE = POINT.copy()
PEACE[9:13] = [[0.52, 0.65, 0.01], [0.54, 0.5, 0.02], [0.56, 0.35, 0.03], [0.58, 0.2, 0.04]]
FIST = POINT.copy()
FIST[5:9] = POINT[9:13] - [0.05, 0, 0]
TOGETHER = PEACE.copy()
TOGETHER[9:13, 0] = 0.47
PINCH = POINT.copy()
PINCH[4] = [0.395, 0.55, -0.02]
PINCH[8] = [0.412, 0.55, -0.016]
ANGLE = POINT.copy()
ANGLE[1:5] = PALM[1:5]
THUMB = FIST.copy()
THUMB[4] = THUMB[2] - [0, 0.3, 0]
BLANK = np.zeros((480, 640, 3), dtype=np.uint8)


def turned(hand, angle, pivot):
    c, s = np.cos(angle), np.sin(angle)
    hand = hand.copy()
    hand[:, :2] = (hand[:, :2] - pivot) @ [[c, s], [-s, c]] + pivot
    return hand


def events(sequence):
    motion = Motion()
    return [
        event
        for i, points in enumerate(sequence)
        if (event := motion.update(points, classify(points), i / 30))
    ]


class GestureTests(unittest.TestCase):
    def test_original_poses_at_camera_aspect_ratios(self):
        for hand, name in ((PALM, "open_palm"), (POINT, "pointing"), (PEACE, "peace_sign")):
            for ratio in (1, 3 / 4, 9 / 16):
                with self.subTest(pose=name, ratio=ratio):
                    self.assertEqual(classify(hand * [1, ratio, 1]).name, name)

    def test_specific_poses_win_over_finger_counts(self):
        self.assertEqual(classify(TOGETHER).name, "directional_pointing")
        self.assertEqual(classify(PINCH).name, "pinch")
        folded = FIST.copy()
        folded[4] = folded[8] = [0.43, 0.75, 0.02]
        self.assertEqual(classify(folded).name, "fist")
        beside = POINT.copy()
        beside[1:5] = [[0.47, 0.75, 0.01], [0.45, 0.65, 0.01], [0.445, 0.56, 0.01], [0.44, 0.47, 0.01]]
        for ratio in (1, 3 / 4):
            self.assertEqual(classify(ANGLE * [1, ratio, 1]).name, "l_shape_pointing")
            self.assertEqual(classify(beside * [1, ratio, 1]).name, "pointing")
        ok = PALM.copy()
        ok[8] = ok[4]
        self.assertEqual(classify(ok).name, "ok_sign")
        three = POINT.copy()
        three[9:17] = PALM[9:17]
        self.assertEqual(classify(three).name, "number_three")
        for dy, name in ((-0.3, "thumbs_up"), (0.3, "thumbs_down")):
            thumb = FIST.copy()
            thumb[4] = thumb[2] + [0, dy, 0]
            self.assertEqual(classify(thumb).name, name)

    def test_swipes_and_waves_do_not_reuse_frames(self):
        for axis, names in enumerate((("left", "right"), ("up", "down"))):
            for sign, name in zip((-1, 1), names):
                delta = np.eye(3)[axis] * sign
                path = [PALM + x * delta for x in np.linspace(-0.12, 0.12, 9)]
                self.assertEqual(events(path + [path[-1]] * 40), ["swipe_" + name])
                wave = "hand_wave_horizontal" if axis == 0 else "hand_wave_vertical"
                self.assertEqual(events(path + path[::-1]), [wave])
        self.assertEqual(events([PALM] * 60), [])

    def test_fist_open_and_rotation(self):
        self.assertEqual(events([FIST] * 6 + [PALM] * 20), ["fist_to_open_palm"])
        for sign, name in ((1, "clockwise"), (-1, "counterclockwise")):
            for pivot in ([0.5, 0.6], PALM[0, :2]):
                path = [turned(PALM, angle, pivot) for angle in np.linspace(0, sign * 1.5, 15)]
                self.assertEqual(events(path), ["palm_rotation_" + name])
        # Opening a sideways hand is not a turn, and waving from the elbow is not one either.
        self.assertEqual(events([turned(POINT, 1.6, PALM[0, :2])] * 4 + [PALM] * 12), [])
        swing = [turned(PALM, angle, [0.5, 1.2]) for angle in np.linspace(-0.56, 0.56, 9)]
        self.assertEqual(events(swing + swing[::-1]), ["hand_wave_horizontal"])

    def test_travel_is_a_share_of_the_frame_side_at_any_shape(self):
        for width, height in ((640, 480), (1280, 720), (720, 1280)):
            diagonal = 0.24 * max(width, height)
            for travel, expected in (
                ((0.24, 0), ["swipe_right"]),
                ((0, 0.24), ["swipe_down"]),
                ((diagonal / width, diagonal / height), []),
            ):
                with self.subTest(size=(width, height), travel=travel):
                    preview = Preview(parse_args([]))
                    path = [PALM + [*np.multiply(travel, part), 0] for part in np.linspace(-0.5, 0.5, 9)]
                    for i, hand in enumerate(path + [path[-1]] * 12):
                        frame = Frame(np.zeros((height, width, 3), np.uint8), None, i / 30, 30)
                        preview.render(frame, [("Right", hand)])
                    self.assertEqual([name for name in preview.counts if name != "open_palm"], expected)

    def test_preview_keeps_hands_separate_and_forgets_a_lost_hand(self):
        preview = Preview(parse_args(["--drag"]))
        color = np.zeros((480, 640, 3), dtype=np.uint8)
        for i in range(12):
            hands = [("Left", FIST if i < 6 else PALM), ("Right", PALM)]
            preview.render(Frame(color, None, i / 30, 30), hands[::-1] if i % 2 else hands)
        self.assertIsNone(preview.owner)
        self.assertEqual(preview.counts["fist_to_open_palm"], 1)
        self.assertEqual(set(preview.recent), {"Left"})
        preview.render(Frame(color, None, 0.45, 30), [])
        self.assertFalse(preview.motions)
        self.assertFalse(preview.recent)


class Windows:
    """Stands in for win32api and win32con and records what would have been sent."""

    error = OSError
    VK_F8, KEYEVENTF_KEYUP = 0x77, 2
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = "left down", "left up"
    MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = "right down", "right up"
    MOUSEEVENTF_WHEEL = "wheel"

    def __init__(self):
        self.f8, self.sent, self.cursor = True, [], None
        self.screen = {76: 0, 77: 0, 78: 640, 79: 480}
        self.GetSystemMetrics = self.screen.get

    def GetAsyncKeyState(self, _):
        return -0x8000 if self.f8 else 0

    def SetCursorPos(self, position):
        self.cursor = position

    def mouse_event(self, event, *_):
        self.sent.append(event)

    def keybd_event(self, key, _, flags, __):
        self.sent.append((key, flags))


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.windows = Windows()
        for change in (
            patch("sys.platform", "win32"),
            patch.dict("sys.modules", win32api=self.windows, win32con=self.windows),
        ):
            change.start()
            self.addCleanup(change.stop)
        self.now = 100.0
        self.start()

    def start(self, *options):
        self.control = (preview := Preview(parse_args(["--control", *options]))).control
        self.preview = preview

    def step(self, after=0.0):
        """Let the worker look once, without a new camera frame, and return what it sent."""
        before = len(self.windows.sent)
        self.control.step(self.now + after)
        return self.windows.sent[before:]

    def show(self, *poses):
        """Show one camera frame per pose, or list of hands, and return what each one sent."""
        sent = []
        for pose in poses:
            self.now += 1 / 30
            hands = pose if isinstance(pose, list) else [] if pose is None else [("Right", pose)]
            self.preview.render(Frame(BLANK, None, self.now, 30), hands)
            sent.append(self.step())
        return sent

    def press_f8_again(self):
        self.windows.f8 = False
        self.assertEqual(self.step(), [])
        self.windows.f8 = True

    def test_click_needs_three_matching_frames_and_repeats_after_a_real_change(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bindings.yaml"
            path.write_text("directional_pointing: click\npeace_sign: click\npointing: move\n")
            for poses, clicks in (
                ([TOGETHER, PEACE] * 4, 0),
                ([TOGETHER] * 9, 1),
                ([TOGETHER] * 3 + [POINT] + [TOGETHER] * 4, 1),
                ([TOGETHER] * 3 + [PEACE] * 4, 1),
                ([TOGETHER] * 3 + [POINT] * 3 + [TOGETHER] * 3, 2),
            ):
                self.start("--bindings", str(path))
                self.assertEqual(sum(self.show(*poses), []), ["left down", "left up"] * clicks)

    def test_finger_counts_under_one_pose_name_are_separate_actions(self):
        four = PALM.copy()
        four[1:5] = POINT[1:5]
        self.assertEqual({classify(hand * [1, 3 / 4, 1]).name for hand in (four, PALM)}, {"open_palm"})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bindings.yaml"
            path.write_text("number_four: drag\nnumber_five: move\n")
            self.start("--bindings", str(path))
        self.assertEqual(self.show(four, PALM, four), [[]] * 3)
        self.press_f8_again()
        self.assertEqual(self.show(*[four] * 3, *[PALM] * 3), [[], [], ["left down"], [], [], ["left up"]])

    def test_drag_outlasts_a_flicker_and_ends_with_another_pose(self):
        self.assertEqual(self.show(*[ANGLE] * 4), [[], [], ["left down"], []])
        held = self.windows.cursor
        self.assertEqual(self.show(POINT + [0.1, 0, 0]), [[]])
        self.assertEqual(self.windows.cursor, held)
        self.assertEqual(self.show(ANGLE, POINT, POINT, POINT), [[], [], [], ["left up"]])
        # Poses that keep alternating never last three frames; time ends the drag instead.
        self.show(*[ANGLE] * 3, POINT)
        self.assertEqual(self.step(0.14), [])
        self.assertEqual(self.step(0.16), ["left up"])

    def test_interrupted_drag_releases_at_once_and_waits_for_f8(self):
        interruptions = {
            "lost hand": lambda: self.show(None)[0],
            "second hand": lambda: self.show([("Right", ANGLE), ("Left", ANGLE)])[0],
            "other hand": lambda: self.show([("Left", ANGLE)])[0],
            "stalled camera": lambda: self.step(0.26),
        }
        for name, interrupt in interruptions.items():
            with self.subTest(name):
                self.press_f8_again()
                self.assertEqual(self.show(*[ANGLE] * 3)[-1], ["left down"])
                self.assertEqual(interrupt(), ["left up"])
                self.assertEqual(sum(self.show(*[ANGLE] * 5), []), [])
                self.assertIn("release F8", self.control.status[1])
        self.press_f8_again()
        self.assertEqual(self.show(*[ANGLE] * 3)[-1], ["left down"])
        self.windows.f8 = False
        self.assertEqual(self.step(0.01), ["left up"])

    def test_frames_the_worker_missed_neither_act_nor_hide_an_interruption(self):
        def frame(pose, after=0.03):
            self.now += after
            hands = [] if pose is None else [("Right", pose)]
            self.preview.render(Frame(BLANK, None, self.now, 30), hands)

        for pose, pending in ((ANGLE, 2), (PINCH, 1)):
            self.assertEqual(self.show(*[pose] * pending), [[]] * pending)
            frame(pose)
            frame(None)
            self.assertEqual(self.step(), [])
        # Two frames before the worker looks are not two more consecutive ones.
        self.show(ANGLE)
        frame(ANGLE)
        frame(ANGLE)
        self.assertEqual(self.step(), [])
        self.assertEqual(self.show(ANGLE, ANGLE), [[], ["left down"]])
        self.windows.f8 = False
        self.assertEqual(self.step(), ["left up"])

        for name, hidden in {
            "lost hand": lambda: frame(None),
            "lost hand after unclear poses": lambda: (self.show(POINT), frame(PEACE, 0.1), frame(None, 0.1)),
            "reset": self.preview.reset,
            "camera gap": lambda: setattr(self, "now", self.now + 0.3),
        }.items():
            with self.subTest(name), patch("main.time.monotonic", lambda: self.now):
                self.windows.f8 = True
                self.show(*[ANGLE] * 3)
                hidden()
                frame(ANGLE)
                self.assertEqual(self.step(), ["left up"])
                self.assertEqual(sum(self.show(*[ANGLE] * 5), []), [])
                self.press_f8_again()

    def test_frames_from_before_f8_do_not_count(self):
        self.windows.f8 = False
        self.show(*[POINT] * 5, *[PINCH] * 5)
        self.assertIsNone(self.windows.cursor)
        self.windows.f8 = True
        self.assertEqual(self.step(0.01), [])
        self.now += 0.01
        self.assertEqual(self.show(PINCH, PINCH, PINCH), [[], ["left down", "left up"], []])

    def test_fingertip_motion_survives_pose_changes_without_sending_shortcuts(self):
        self.start("--smoothing", "none")
        self.show(POINT, PEACE, FIST)
        self.assertIsNotNone(self.windows.cursor)
        before = self.windows.cursor
        self.show(TOGETHER + [0.2, 0, 0])
        self.assertGreater(self.windows.cursor[0], before[0])
        for pose in (FIST, THUMB, PEACE, TOGETHER, PALM):
            self.show(pose, pose, pose)
        self.assertEqual(self.windows.sent, [])

    def test_pointer_spans_all_monitors_and_clicks_stay_where_it_pointed(self):
        def at(hand, x, y):
            return hand + [x - hand[8, 0], y - hand[8, 1], 0]

        self.windows.screen.update({76: -1920, 77: -200, 78: 4480, 79: 1640})
        self.start("--smoothing", "none")
        for x, y, corner in ((0.15, 0.15, (-1920, -200)), (0.9, 0.9, (2559, 1439))):
            self.show(*[at(POINT, x, y)] * 3)
            self.assertEqual(self.windows.cursor, corner)
        # These two fingertips fall on the same preview pixel.
        cursors = [self.show(at(POINT, x, 0.5)) and self.windows.cursor for x in (0.5, 0.5003)]
        self.assertNotEqual(*cursors)
        self.assertEqual(self.show(None, *[at(PINCH, 0.6, 0.6)] * 2)[-1], ["left down", "left up"])
        self.assertEqual(self.windows.cursor, cursors[-1])
        self.press_f8_again()
        self.assertEqual(self.show(*[at(PINCH, 0.5, 0.5)] * 2)[-1], ["left down", "left up"])
        self.assertEqual(self.windows.cursor, (320, 620))

    def test_pinch_click_rewinds_fingertip_drift_before_contact(self):
        self.start("--smoothing", "none")
        self.show(*[POINT] * 6)
        target = self.windows.cursor
        self.show(*(POINT + [offset, 0, 0] for offset in (0.01, 0.025, 0.04)))
        self.assertNotEqual(self.windows.cursor, target)
        positions = []
        self.windows.mouse_event = lambda event, *_: positions.append((event, self.windows.cursor))
        self.show(*[PINCH] * 6, None, *[PINCH] * 4)
        self.assertEqual(positions, [("left down", target), ("left up", target)])
        self.show(*[POINT] * 4, *[PINCH] * 3)
        self.assertEqual(len(positions), 4)

    def test_scroll_repeats_and_refused_input_pauses(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bindings.yaml"
            path.write_text("thumbs_up: scroll_up\nl_shape_pointing: drag\n")
            self.start("--bindings", str(path))
        self.assertEqual(sum(self.show(*[THUMB] * 30), []), ["wheel"] * 5)
        self.show(*[ANGLE] * 3)
        self.windows.SetCursorPos = Mock(side_effect=OSError("locked"))
        self.assertEqual(self.show(ANGLE, ANGLE), [["left up"], []])
        self.assertIn("REFUSED", self.control.status[1])

    def test_preview_never_shows_live_without_a_hand_and_help_fits_a_small_frame(self):
        def lines(size, *hands):
            """Return the text and lower edge of each line drawn at the left."""
            drawn = []

            def spy(view, text, x, y, *color):
                bottom = label(view, text, x, y, *color)
                if x == 0:
                    drawn.append((text, bottom))
                return bottom

            self.now += 1 / 30
            blank = np.zeros((*size[::-1], 3), np.uint8)
            with patch("main.label", spy):
                self.preview.render(Frame(blank, None, self.now, 30), list(hands))
            return drawn

        self.show(*[ANGLE] * 3)
        shown = [text for text, _ in lines((640, 480))]
        self.assertIn("DRAG STOPPED (no hand): release F8", shown)
        self.step()
        self.assertIn(self.control.status[1], shown)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "bindings.yaml"
            names = sorted(POSES)
            path.write_text("".join(f"{name}: double_click\n" for name in names))
            self.start("--bindings", str(path))
        self.preview.help = True
        for size, hidden in (((320, 240), True), ((640, 480), False)):
            rows = lines(size)
            edges = [bottom for _, bottom in rows]
            self.assertEqual(edges, sorted(set(edges)))
            self.assertLessEqual(edges[-1], size[1])
            self.assertEqual(" more" in rows[-1][0], hidden)

    def test_worker_releases_while_the_camera_is_blocked(self):
        self.control.worker.start()
        self.addCleanup(self.control.close)
        deadline = time.monotonic() + 5
        while not self.windows.sent and time.monotonic() < deadline:
            self.preview.render(Frame(BLANK, None, time.monotonic(), 30), [("Right", ANGLE)])
            time.sleep(0.02)
        self.windows.f8 = False
        while len(self.windows.sent) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.windows.sent, ["left down", "left up"])
        self.control.close()
        self.assertFalse(self.control.worker.is_alive())

    def test_escape_quits_only_without_control(self):
        # The default open palm types Escape, and the preview itself may have the focus.
        for options, presses in ((["--control"], 3), ([], 1)):
            stream = (Frame(BLANK.copy(), None, time.monotonic(), 30) for _ in range(9))
            with (
                patch("main.frames", return_value=stream),
                patch("cv2.imshow"),
                patch("cv2.destroyAllWindows"),
                patch("cv2.getWindowProperty", return_value=1),
                patch("cv2.waitKey", side_effect=[27, 27, ord("Q")]) as key,
            ):
                run(parse_args(options))
            self.assertEqual(key.call_count, presses)
