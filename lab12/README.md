# Lab 12 — Two clocks, one timeline

Bench measurements from `arecord`, a CSI camera stream, and timestamps logged across both pipelines provide the inputs for this lab. The code implements clock arithmetic and skew calibration—the checks needed before downstream multimodal fusion can trust a shared timeline.

That sentence is the whole lab. Two sensors bolted to the same board disagree by more than half a second before anything goes wrong because the audio ladder carries a vote and the camera sits behind a driver queue, a cheap crystal running at 500 ppm eats a quarter-second matching window in under nine minutes, pairing uncompensated timestamps matches nothing at all, and an OR fusion rule turns two clean sensors into an alarm clock when common-mode noise passes through both streams. By verifying clock limits and pipeline timestamps (`clock_model.py`) and sizing matching windows against trapezoidal grid coverage (`skew_calib.py`), you will align two independent sensor streams onto a single timeline.

## What this lab is built around

This lab is built around verifying shared monotonic clocks, measuring grid quantisation floors and pipeline timestamp triples, and sizing matching windows against bounded grid noise. Specifically, it centers on:

- **Clock Verification and Grid Quantisation Floors (`clock_model.py`)**: Measuring the minimum timing disagreement forced by discrete audio hops and camera frames (`quantisation_floor`), validating chronological capture-to-decision timestamps (`stamp_triple`), and providing `clock_agreement_ms` to compare simultaneous readings from two processes. The generated report uses an example timestamp triple and does not itself collect cross-process clock readings.
- **Window Sizing and Trapezoidal Grid Coverage (`skew_calib.py`)**: Checking whether a declared fusion window covers the maximum measured residual with a 2x comfort margin (`window_covers_residual`), computing exact trapezoidal grid coverage for a given half-width (`coverage`), and finding the plateau and saturation knees of the coverage curve (`coverage_knee`).

## What You Will Build

Throughout this lab, you will build **6 functions** across `clock_model.py` (3) and `skew_calib.py` (3):

- `quantisation_floor` (in `clock_model.py`): A grid floor calculator that computes the worst-case and RMS skew forced by `hop_ms` and `frame_ms_`, identifies which sensor grid (`"hop"` or `"frame"`) dominates, and returns its variance share (`dominant_share`) alongside `worst_case_ms`, `rms_ms`, and `ratio`.

- `stamp_triple` (in `clock_model.py`): A chronological timestamp validator that enforces `capture_s <= available_s <= decided_s` (raising `ClockError` on out-of-order stamps) and computes `to_available_ms`, `to_decided_ms`, and `total_ms`.

- `clock_agreement_ms` (in `clock_model.py`): A cross-process clock-reading comparator that accepts equal-length lists of simultaneous readings (`readings_a` and `readings_b`), raises `ClockError` on empty or mismatched lists, and returns the maximum absolute disagreement in milliseconds. The caller must collect the readings from the two processes.

- `window_covers_residual` (in `skew_calib.py`): A window adequacy checker that converts `window_s` to milliseconds, guards against a zero residual (`SkewError`), computes the `margin` (`window_ms / residual_ms`), and reports boolean `covers` (`window_ms > residual_ms`) and `comfortable` (`margin >= 2.0`).

- `coverage` (in `skew_calib.py`): A closed-form trapezoidal integrator that returns the exact fraction (in `[0.0, 1.0]`) of bounded grid-quantisation noise captured by `half_width_ms` across the flat plateau (`<= (b - a) / 2`), sloped transition, and full saturation (`>= (b + a) / 2`) regions.

- `coverage_knee` (in `skew_calib.py`): A coverage geometry helper that computes the two turning points of the trapezoidal coverage curve—`plateau_ends_ms` (`(b - a) / 2`), `full_ms` (`(b + a) / 2`), and `coverage_at_plateau` (`2 * plateau_ends_ms / b`).

## How to Record Audio

1. Connect the microphone to Jetson Nano.
2. Run the bash command - `arecord -l`
3. Find your card and device number. In example below, card number is 2 and device number is 0. 
```bash
  Subdevice #0: subdevice #0
card 1: APE [NVIDIA Jetson Orin Nano APE], device 19: tegra-dlink-19 XBAR-ADMAIF20-19 []
  Subdevices: 1/1
  Subdevice #0: subdevice #0
card 2: Device [USB PnP Sound Device], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
  Subdevice #0: subdevice #0
```
4. Use command `arecord -D plughw:2,0 -f S16_LE -r 44100 -c 1 -d 10 test_voice.wav` to record a 10 sec audio. `-d 10` sets the time in seconds.

## How to Capture Synchronized Audio and Vision Events (`capture_av.py`)

To record audio and CSI camera motion events using the same `time.monotonic()` clock:

1. Verify your microphone card/device ID via `arecord -l` (e.g., `plughw:0,0` or `plughw:2,0`) and verify your CSI camera is detected at `/dev/video0`.
2. Run `capture_av.py` while performing 5 distinct physical impacts (such as striking a block of wood) in front of the camera:
```bash
python3 capture_av.py --alsa-device plughw:0,0 --sensor-id 0 --duration 15 --threshold 2.5
```
   - `--alsa-device`: Your ALSA microphone identifier from `arecord -l` (defaults to `plughw:2,0`; specify the value found on your board).
   - `--sensor-id`: CSI camera port index (`0` for `CAM0` / `/dev/video0`, `1` for `CAM1`).
   - `--duration`: Total capture duration in seconds.
   - `--threshold`: Frame-to-frame mean pixel intensity difference required to trigger a vision event (lower this value to `1.5`–`3.0` if small hand/object motions are missed; raise it if background flicker causes false triggers).
3. Confirm that the script produces three files in your working directory:
   - `recording.wav`: The recorded mono audio track.
   - `vision_events.json`: Detected visual events with monotonic `capture_s`, `available_s`, and `decided_s` timestamps. `capture_s` is estimated as `available_s` minus one nominal frame interval; it is not a hardware sensor timestamp.
   - `capture_meta.json`: The monotonic timestamp taken immediately before launching `arecord`, the timestamp after it stops, and the process-level elapsed duration (`elapsed_wall_s`). Audio startup/shutdown time is included, so this is not the exact first-to-last-sample duration. Vision timestamps are on the monotonic clock; the audio start is approximate, and event pairing/calibration is needed to estimate the offset.

## How to Write code

The instructions for writing the code are provided in slides in `Module` on ELMS. The slide numbers for each of the function are mentioned below -

1. `quantisation_floor (clock_model.py)`: pages 1-2
2. `stamp_triple (clock_model.py)`: pages 3-4
3. `clock_agreement_ms (clock_model.py)`: pages 5-6
4. `window_covers_residual (skew_calib.py)`: pages 7-8
5. `coverage (skew_calib.py)`: pages 9-10
6. `coverage_knee (skew_calib.py)`: pages 11-12

For a meaningful codec drift estimate, `--elapsed-s` must be measured from the first audio sample to the last, not from launching and stopping `arecord`. `capture_meta.json` records process-level elapsed time, which includes recorder startup/shutdown and is not suitable for that estimate. Without `--elapsed-s`, the clock report uses WAV nominal duration and the resulting rate is an assumption, not an independent hardware-clock measurement.

## How to clone lab12 code

```bash
git remote add upstream https://github.com/YOUR_USERNAME/YOUR_REPO.git
git pull upstream main
git push origin main
```

## How to Run

```bash
cd lab12/

# 1. Run clock model and quantisation floor analysis
python3 clock_model.py recording.wav -o clock_report.json

# 2. Run A/V skew calibration and window coverage checks
python3 skew_calib.py recording.wav -v vision_events.json -o calibration_output.json
```

## How to Debug your code

There is only one way to debug code - 
1. One way is to use breakpoints. For that, we use `pdb` the package and `pdb.set_trace()` to add a breakpoint at any line of code. 

## How to save your work

For saving your work, you create a new branch named `solution12` by running the following command.
```bash
git switch -c solution12
```

After this, push your changes with following set of commands - 
```bash
git add .
git commit -m "Implement clock verification and skew coverage functions"
git push -u origin solution12
```

## Before you hand in
Run your code and verify that its output matches the provided sample files. Once you have confirmed that everything is working correctly, push your changes to a new branch. Before submitting the link to your branch on Canvas, please verify that the branch contains the code you wrote and that all of your changes have been successfully pushed.
