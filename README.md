<p align="center"><img src="docs/images/logo.svg" width="120" alt="AirGesture logo"></p>
<h1 align="center">AirGesture</h1>
<p align="center">Track hand poses and motion with a webcam, or use gestures to control the Windows cursor.</p>
<p align="center">
  <a href="#run">Run</a> ·
  <a href="#inputs-and-tools">Inputs and tools</a> ·
  <a href="#depth">Depth</a> ·
  <a href="#optional-windows-control">Windows control</a>
</p>

The preview window labels each hand with its pose and motion. A webcam is enough:
the MediaPipe Hands models are bundled, and no GPU runtime or device SDK is needed.

On Windows you can also control the cursor. Start with `--control`, show one hand
and hold **F8**:

<table>
  <tr>
    <th width="33%">Move</th>
    <th width="33%">Click</th>
    <th width="33%">Drag</th>
  </tr>
  <tr>
    <td><img src="docs/images/move.svg" width="260" alt="Pointing hand moving a cursor"></td>
    <td><img src="docs/images/click.svg" width="260" alt="Thumb and index fingertips touching"></td>
    <td><img src="docs/images/drag.svg" width="260" alt="Thumb and index finger in an L"></td>
  </tr>
  <tr>
    <td align="center" valign="top">The cursor follows your index fingertip.</td>
    <td align="center" valign="top">Touch your thumb and index fingertips together, with the other fingers folded.</td>
    <td align="center" valign="top">Make an L with your thumb and index finger, then move. Release F8 to drop.</td>
  </tr>
</table>

## Run

Use 64-bit CPython 3.12 (x64 on Windows) and PowerShell:

```powershell
git clone https://github.com/GouQi12138/AirGesture.git
cd AirGesture
python3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

If `python3.12` is not found, create the environment with `py -3.12 -m venv .venv`.

Use `--camera 1` for a different device or `--width 1280 --height 720 --fps 30`
to request a capture format. Use the full model (default) for control or try
`--lite` for a smaller model. The image
is mirrored. Each hand is labelled at the wrist with its pose and the number of
extended fingers. Try the poses [listed below](#optional-windows-control).

Motion is recognized too: open a fist, wave an open palm back and forth, turn it
in place by at least 60 degrees, or swipe and stop. A swipe or wave must cover 15%
of the frame's width or height. Each visible hand has its own motion history.

Press **H** for help in the window and **Q** to exit. **Esc** also exits, except
with `--control`. **L** toggles landmarks, **T** the pointer trail, **S**
statistics, **D** depth and **X** resets tracking history and the canvas. **C**
saves the displayed frame as JPEG and **R** starts or stops an MP4 recording,
which keeps real time even when tracking is slower than the camera. Files are
timestamped in the current directory. Nothing is saved by default.

## Inputs and tools

Append options to `main.py`:

- `--drag`: point at a block, then hold your index and middle fingers together
  or form an L to drag. You can also slide onto a block. Change pose to release.
- `--image photo.jpg`: use the same gestures to pan the image. Without a path,
  `--image` shows a practice image.
- `--hand Right` or `--hand Left`: choose the pointer hand. Otherwise exactly
  one unambiguous hand must be visible. `--smoothing` accepts `exponential`
  (default), `kalman` or `none`.
- `--video input.mp4 --headless --record`: replay using video time, write an
  annotated MP4 and print pose counts and motion events. A warning reports a
  video that ends before its stated length, as some trimmed clips do. For a
  bounded camera check without a window or recording use `--headless --frames 60`.
- `--config settings.yaml`: read `hand_tracking` settings (`max_hands`,
  `model_complexity`, `detection_confidence`, `tracking_confidence`). A directory
  selects its `main_config.yaml`. Use `--help` for command-line settings.

## Depth

**D** or `--show-depth` shows depth in any mode. `--mode depth` shows the index
tip's Z relative to the wrist, in image-width units. More negative means closer.
A webcam alone does not measure the distance to your hand in centimetres.

`--mode stereo --left-camera 0 --right-camera 1 --calibration pair.yaml`
requires synchronized cameras with the same resolution. For **already rectified**
images, provide `image_width`, `image_height`, `baseline_cm` (lens separation)
and `focal_length_px`. For raw frames provide the dimensions, `camera_matrix_left`,
`camera_matrix_right`, `distortion_left`, `distortion_right`, `R` and `T` from
OpenCV stereo calibration instead. Use millimetres for translation `T`. The
nearest measurable distance is focal length times baseline divided by 80: about
45 cm at 600 px and 6 cm.

For `--mode realsense`, connect an Intel RealSense camera and install
`pyrealsense2` in the environment. Both metric modes show aligned depth in
millimetres and a depth map in the corner, where warm is near and black was not
measured. Relative Z is never averaged with a metric distance.

## Optional Windows control

Run `main.py --control` with a live camera. Hold **F8** to control the cursor;
release it to stop. The focused application also receives F8. Quit with **Q**.

1. **Move:** follow the index fingertip inside the outlined box, which maps to
   all monitors. You don't need to hold a specific pointing pose.
2. **Click:** aim, then touch your thumb and index fingertips together with
   the other fingers folded. Two consecutive frames confirm the click.
   To click again, first open your whole hand for three frames or release F8.
   Opening only the thumb and index finger makes an L, which starts a drag.
   To compensate for finger movement while closing the pinch, the cursor
   rewinds up to three movement frames before clicking. After a tracking gap
   it keeps the last aim. With no previous aim during this F8 hold, it uses
   the fingertip.
3. **Drag:** make an L with thumb and index. Move, then release F8 to drop.

A drag ends when another action is confirmed (two frames for a pinch click,
three otherwise), or after 0.15 seconds of unclear poses. It ends at once
when you release F8, your hand leaves, a second hand appears
without `--hand`, or no camera frame arrives for 0.25 seconds. After those, release
F8 and hold it again to continue; after unclear poses, just form the L again. The
top line says what the control is waiting for.

Other poses do not trigger shortcuts by default. `--bindings controls.yaml`
replaces the whole mapping. For example:

```yaml
fingertip: move
pinch: click
l_shape_pointing: drag
peace_sign: right_click
number_three: page_down
```

Named poses take precedence over `number_one` through `number_five`, then
`fingertip: move` applies if set. Other names: `pointing`, `directional_pointing`
(two fingers together), `thumbs_up`, `thumbs_down`, `thumbs_out`, `fist`,
`ok_sign` (thumb and index touching with three fingers extended) and `open_palm`.
Optional actions: `double_click`, `scroll_up`, `scroll_down`, `space`, `enter`,
`escape`, `page_up`, `page_down`, `f1` through `f5`. Only scrolling repeats.
Video replay and headless processing cannot send Windows input.

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use landmark sequences, synthetic stereo images and video replay through
the actual tracker. Cameras, RealSense and Windows actions use test doubles; the
tests do not need a camera or move the system cursor.
