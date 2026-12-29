from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from airgesture.control import Canvas, Pointer
from airgesture.sources import Stereo, realsense
from main import depth_text, parse_args, run, screenshot


class PipelineTests(unittest.TestCase):
    def test_tracking_config_and_command_line_override(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "main_config.yaml"
            path.write_text(
                "hand_tracking:\n  max_hands: 1\n  detection_confidence: 0.8\n  model_complexity: 0\n"
            )
            args = parse_args(["--config", directory, "--max-hands", "2"])
            self.assertEqual((args.max_hands, args.detection_confidence, args.lite), (2, 0.8, True))

    def test_realsense_uses_aligned_depth_scale_and_stops_after_frame_loss(self):
        rs = Mock()
        pipeline = rs.pipeline.return_value
        sensor = pipeline.start.return_value.get_device.return_value.first_depth_sensor.return_value
        sensor.get_depth_scale.return_value = 0.00025
        aligned = rs.align.return_value.process.return_value
        aligned.get_color_frame.return_value.get_data.return_value = np.zeros((2, 2, 3), np.uint8)
        aligned.get_depth_frame.return_value.get_data.return_value = np.array(
            [[4000, 0], [3000, 2000]], np.uint16
        )
        with patch.dict("sys.modules", pyrealsense2=rs):
            stream = realsense()
            frame = next(stream)
            np.testing.assert_array_equal(frame.depth, [[1000, 0], [750, 500]])
            aligned.get_depth_frame.return_value = None
            with self.assertRaisesRegex(RuntimeError, "aligned frame pair"):
                next(stream)
        pipeline.stop.assert_called_once()

    def test_rectified_stereo_and_unavailable_depth(self):
        with TemporaryDirectory() as directory:
            calibration = Path(directory) / "pair.yaml"
            calibration.write_text(
                "image_width: 320\nimage_height: 240\nbaseline_cm: 6\nfocal_length_px: 400\n"
            )
            pair = Stereo((320, 240), calibration)
            left = np.random.default_rng(123).integers(0, 256, (240, 320, 3), dtype=np.uint8)
            _, depth = pair.measure(left, np.roll(left, -20, axis=1))
            # 60 mm separation * 400 px focal length / 20 px disparity = 1200 mm.
            self.assertAlmostEqual(float(np.median(depth[50:190, 120:250])), 1200, delta=5)
            points = np.zeros((21, 3))
            self.assertEqual(depth_text(points, depth), "index depth unavailable")
            points[8, 2] = -0.04
            self.assertIn("-0.040 rel.", depth_text(points, None))

    def test_drag_release_pan_and_pointer_bounds(self):
        color = np.zeros((240, 320, 3), dtype=np.uint8)
        for method in ("none", "exponential", "kalman"):
            pointer = Pointer(method)
            self.assertEqual(pointer.update(np.array([0.99, -0.1]), (320, 240), 0), (319, 0))
            x, y = pointer.update(np.array([0.4, 0.6]), (320, 240), 0.05)
            self.assertTrue(0 < x < 319 and 0 < y < 239)
        board = Canvas((320, 240), None)
        board.render(color, (80, 120), True)
        board.render(color, (0, 0), True)
        board.render(color, None, False)
        board.render(color, (319, 239), True)
        np.testing.assert_array_equal(board.blocks[0], [0, 0])
        image = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        pan = Canvas((320, 240), image)
        pan.render(color, (0, 0), True)
        view = pan.render(color, (160, 120), True)
        np.testing.assert_array_equal(view, image[:240, :320])

    def test_video_replay_recording_and_capture_without_a_camera(self):
        with TemporaryDirectory() as directory, chdir(directory):
            source = cv2.VideoWriter("input.avi", cv2.VideoWriter_fourcc(*"MJPG"), 12, (320, 240))
            self.assertTrue(source.isOpened())
            try:
                for i in range(4):
                    image = np.zeros((240, 320, 3), dtype=np.uint8)
                    image[:100, :80] = (30 + 50 * i, 0, 0)
                    source.write(image)
            finally:
                source.release()
            run(parse_args(["--video", "input.avi", "--record", "--headless"]))
            (recording,) = Path.cwd().glob("*.mp4")
            result = cv2.VideoCapture(str(recording))
            try:
                self.assertEqual(result.get(cv2.CAP_PROP_FPS), 12)
                for i in range(4):
                    ok, image = result.read()
                    self.assertTrue(ok)
                    self.assertEqual(image.shape, (240, 320, 3))
                    self.assertAlmostEqual(int(image[40, 300, 0]), 30 + 50 * i, delta=10)
                self.assertFalse(result.read()[0])
            finally:
                result.release()
            self.assertEqual(cv2.imread(screenshot(image)).shape, image.shape)
            with patch("cv2.imwrite", return_value=False), self.assertRaises(OSError):
                screenshot(image)
