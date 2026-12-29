# AirGesture

One application tracks hands, shows poses and motion, and can move objects
inside the preview. It uses the bundled MediaPipe Hands models. No separate
Surface build, model download, GPU runtime or device SDK is needed for a webcam.

## Run

Use 64-bit CPython 3.12 (x64 on Windows) and PowerShell from this folder:

```powershell
python3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Use `--camera 1` for a different device, `--lite` for the smaller model, or
`--width 1280 --height 720 --fps 30` to request a capture format. The image is
mirrored. The overlay shows the pose, extended finger count and palm direction.
Try pointing, two fingers together, a V, an L, thumbs up/down/out, OK, a fist
or an open palm. Open a fist, rotate a palm, wave back and forth, or swipe and
stop. Each visible hand has its own motion history.

Press **Q** or **Esc** to exit. **L** toggles landmarks, **T** the pointer trail,
**S** statistics, **D** depth and **X** resets tracking history and the canvas.
**C** saves the displayed frame as JPEG and **R** starts or stops MP4 recording.
Files are timestamped in the current directory. Nothing is saved by default.

## Inputs and tools

Append options to `main.py`:

- `--drag`: point at a block, then hold your index and middle fingers together
  or form an L to drag. Change pose to release.
- `--image photo.jpg`: use the same gestures to pan the image.
- `--hand Right` or `--hand Left`: choose the pointer hand. Otherwise exactly
  one unambiguous hand must be visible. `--smoothing` accepts `exponential`
  (default), `kalman` or `none`.
- `--video input.mp4 --headless --record`: replay using video time, write an
  annotated MP4 and print pose counts and motion events. For a bounded camera
  check without a window or recording use `--headless --frames 60`.
- `--config settings.yaml`: read `hand_tracking` settings (`max_hands`,
  `model_complexity`, `detection_confidence`, `tracking_confidence`). A directory
  selects its `main_config.yaml`. Use `--help` for command-line settings.

## Depth

`--mode depth` shows the index tip's Z relative to the wrist, in image-width
units. More negative means closer. A webcam alone does not measure the distance
to your hand in centimetres.

`--mode stereo --left-camera 0 --right-camera 1 --calibration pair.yaml`
requires synchronized cameras with the same resolution. For **already rectified**
images, provide `image_width`, `image_height`, `baseline_cm` (lens separation)
and `focal_length_px`. For raw frames provide the dimensions, `camera_matrix_left`,
`camera_matrix_right`, `distortion_left`, `distortion_right`, `R` and `T` from
OpenCV stereo calibration instead. Use millimetres for translation `T`.

For `--mode realsense`, connect an Intel RealSense camera and install
`pyrealsense2` in the environment. Both metric modes show aligned depth in
millimetres. Black pixels indicate no measurement; relative Z is never averaged
with a metric distance.

## Optional Windows control

Use `--control` only with a live preview. **Hold F8** to send actions to Windows.
Release F8 or remove your hand to stop. A pose must persist for three frames
before a click, key, scroll or drag begins. Hold a pointing pose to move, L to
drag, two fingers together to click, V to right-click, or thumb up/down to scroll.
Fist sends Space, OK sends Enter and open palm sends Escape. Keys affect the
focused application. Stop a drag before changing applications.

`--bindings controls.yaml` replaces the mapping. For example:

```yaml
pointing: move
l_shape_pointing: drag
directional_pointing: click
peace_sign: right_click
number_three: page_down
```

Named poses take precedence over `number_one` through `number_five`. See
[control.py](airgesture/control.py) for action names. Video replay and headless
processing cannot send Windows input.

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use landmark sequences, synthetic stereo images and video replay through
the actual tracker. RealSense and Windows actions use test doubles; the tests
do not need a camera or move the system cursor.
