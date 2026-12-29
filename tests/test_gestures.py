import unittest
from unittest.mock import Mock, patch

import numpy as np

from airgesture.gestures import Motion, classify
from airgesture.sources import Frame
from main import Preview, parse_args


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
        together = PEACE.copy()
        together[9:13, 0] = 0.47
        self.assertEqual(classify(together).name, "directional_pointing")
        angle = POINT.copy()
        angle[1:5] = PALM[1:5]
        self.assertEqual(classify(angle).name, "l_shape_pointing")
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
            path = []
            for angle in np.linspace(0, sign * 1.5, 15):
                c, s = np.cos(angle), np.sin(angle)
                hand = PALM.copy()
                hand[:, :2] = (hand[:, :2] - [0.5, 0.6]) @ [[c, s], [-s, c]] + [0.5, 0.6]
                path.append(hand)
            self.assertEqual(events(path), ["palm_rotation_" + name])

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

    def test_windows_drag_releases_on_tracking_loss_and_click_is_not_repeated(self):
        api, codes = Mock(), Mock()
        with patch("sys.platform", "win32"), patch.dict("sys.modules", win32api=api, win32con=codes):
            api.GetSystemMetrics.side_effect = (640, 480) * 12
            preview = Preview(parse_args(["--control"]))
            color = np.zeros((480, 640, 3), dtype=np.uint8)
            drag = POINT.copy()
            drag[1:5] = PALM[1:5]
            api.GetAsyncKeyState.return_value = 0
            for i in range(4):
                preview.render(Frame(color, None, i / 30, 30), [("Right", drag)])
            api.mouse_event.assert_not_called()
            api.SetCursorPos.assert_not_called()
            api.GetAsyncKeyState.return_value = 0x8000
            for i, pose in enumerate([drag] * 4 + [None] + [PEACE] * 7):
                hands = [] if pose is None else [("Right", pose)]
                preview.render(Frame(color, None, (i + 4) / 30, 30), hands)
            self.assertEqual(
                [call.args[0] for call in api.mouse_event.call_args_list],
                [
                    codes.MOUSEEVENTF_LEFTDOWN,
                    codes.MOUSEEVENTF_LEFTUP,
                    codes.MOUSEEVENTF_RIGHTDOWN,
                    codes.MOUSEEVENTF_RIGHTUP,
                ],
            )
