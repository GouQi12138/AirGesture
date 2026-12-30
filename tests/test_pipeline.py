from contextlib import chdir, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from airgesture.control import Canvas, Pointer
from airgesture.sources import Frame, Stereo, frames, realsense
from main import Preview, depth_text, parse_args, run, screenshot


def show(times, **changes):
    """Run on blank frames captured at these times, with any cv2 functions replaced."""
    stream = (Frame(np.zeros((240, 320, 3), np.uint8), None, now, 30) for now in times)
    options = changes.pop("options", [])
    changes = {
        "imshow": Mock(),
        "destroyAllWindows": Mock(),
        "getWindowProperty": Mock(return_value=1),
    } | changes
    with patch("main.frames", return_value=stream), patch.multiple("cv2", **changes):
        run(parse_args(options))


class PipelineTests(unittest.TestCase):
    def test_tracking_config_and_command_line_override(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "main_config.yaml"
            path.write_text(
                "hand_tracking:\n  max_hands: 1\n  detection_confidence: 0.8\n  model_complexity: 0\n"
            )
            args = parse_args(["--config", directory, "--max-hands", "2"])
            self.assertEqual((args.max_hands, args.detection_confidence, args.lite), (2, 0.8, True))
            for value in ("max_hands: true", "max_hands: 1.5", "model_complexity: false", "max_hands: 3"):
                path.write_text(f"hand_tracking:\n  {value}\n")
                with self.subTest(value), redirect_stderr(StringIO()) as shown, self.assertRaises(SystemExit):
                    parse_args(["--config", directory])
                self.assertIn("max_hands" if "max" in value else "model_complexity", shown.getvalue())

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
            stream = realsense(1280, 720, 15)
            frame = next(stream)
            np.testing.assert_array_equal(frame.depth, [[1000, 0], [750, 500]])
            aligned.get_depth_frame.return_value = None
            with self.assertRaisesRegex(RuntimeError, "aligned frame pair"):
                next(stream)
            pipeline.start.side_effect = RuntimeError("no such mode")
            with self.assertRaisesRegex(RuntimeError, "1280x720 at 15 fps: no such mode"):
                next(realsense(1280, 720, 15))
        pipeline.stop.assert_called_once()
        for call in rs.config.return_value.enable_stream.call_args_list:
            self.assertEqual((*call.args[1:3], call.args[4]), (1280, 720, 15))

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
            calibration.write_text("image_width: 320\nimage_height: 240\nbaseline_cm:\n")
            with self.assertRaisesRegex(ValueError, "pair.yaml .* baseline_cm, focal_length_px"):
                Stereo((320, 240), calibration)

    def test_drag_release_pan_and_pointer_bounds(self):
        color = np.zeros((240, 320, 3), dtype=np.uint8)
        for method in ("none", "exponential", "kalman"):
            pointer = Pointer(method)
            self.assertEqual(pointer.update(np.array([1.2, -0.1]), (320, 240), 0), (319, 0))
            x, y = pointer.update(np.array([0.4, 0.6]), (320, 240), 0.05)
            self.assertTrue(0 < x < 319 and 0 < y < 239)
            self.assertEqual(method == "none", abs(x - 0.4 * 319) < 0.01)
        board = Canvas((320, 240), None)
        board.render(color, (80, 120), True)
        board.render(color, (0, 0), True)
        board.render(color, None, False)
        board.render(color, (319, 239), True)
        np.testing.assert_array_equal(board.blocks[0], [0, 0])
        # Grab beside block 2, slide onto it, move, lose the pose for one frame, then move again.
        start = board.blocks[1].copy()
        for x, grab in ((110, True), (160, True), (170, True), (180, False), (190, True)):
            board.render(color, (x, 120), grab)
        np.testing.assert_array_equal(board.blocks[1] - start, [20, 0])
        for x in (200, 210):
            board.render(color, (x, 120), False)
        self.assertIsNone(board.selected)

    def test_pan_keeps_the_camera_visible_and_works_at_any_image_size(self):
        camera = np.full((240, 320, 3), 200, dtype=np.uint8)
        image = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        pan = Canvas((320, 240), image)
        pan.render(camera, (0, 0), True)
        view = pan.render(camera, (160, 120), True)
        np.testing.assert_allclose(view, image[:240, :320] * 0.7 + 60, atol=1)
        for width, height in ((320, 240), (321, 241), (100, 900)):
            limit = Canvas((320, 240), np.zeros((height, width, 3), np.uint8)).limit
            self.assertTrue(np.all(limit >= [320, 240]), limit)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "\u624b\u52bf.png"
            cv2.imencode(".png", image)[1].tofile(path)
            np.testing.assert_array_equal(Preview(parse_args(["--image", str(path)])).image, image)
            path.write_text("not an image")
            with self.assertRaisesRegex(ValueError, "Could not read image"):
                Preview(parse_args(["--image", str(path)]))
        self.assertGreater(Preview(parse_args(["--image"])).image.std(), 10)

    def test_recording_keeps_real_time_and_save_errors_do_not_end_a_live_session(self):
        with TemporaryDirectory() as directory, chdir(directory):
            # Three frames per 0.1 s at 30 fps, and a 100 s stall limited to one second.
            show([0, 0.1, 0.2, 0.3, 100.3], options=["--record", "--headless", "--frames", "9"])
            (recording,) = Path.cwd().glob("*.mp4")
            result = cv2.VideoCapture(str(recording))
            self.assertEqual(result.get(cv2.CAP_PROP_FRAME_COUNT), 1 + 3 * 3 + 30)
            result.release()
            keys = Mock(side_effect=map(ord, "cr.."))
            closed = Mock(return_value=Mock(isOpened=Mock(return_value=False)))
            show(range(4), waitKey=keys, imwrite=Mock(return_value=False), VideoWriter=closed)
            self.assertEqual(keys.call_count, 4)
            with self.assertRaisesRegex(OSError, "Could not open recording"):
                show([0], options=["--record", "--headless", "--frames", "9"], VideoWriter=closed)

    def test_short_video_warns_but_a_lost_camera_fails(self):
        def read(video, decodable):
            capture = Mock()
            capture.get.side_effect = {cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: 5}.get
            capture.grab.side_effect = [True] * decodable + [False]
            capture.retrieve.return_value = True, np.zeros((4, 4, 3), np.uint8)
            source = dict.fromkeys(("camera", "left_camera", "right_camera", "width", "height"), 1)
            with patch("cv2.VideoCapture", return_value=capture), redirect_stderr(StringIO()) as shown:
                count = len(list(frames(mode="basic", video=video, calibration=None, fps=30, **source)))
            capture.release.assert_called_once()
            return count, shown.getvalue()

        clip = Path("clip.mp4")
        self.assertEqual(read(clip, 5), (5, ""))
        count, warning = read(clip, 3)
        self.assertEqual(count, 3)
        self.assertIn("after 3 of 5 reported frames", warning)
        for video, decodable in ((clip, 0), (None, 3)):
            with self.assertRaisesRegex(RuntimeError, "Input stopped"):
                read(video, decodable)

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
