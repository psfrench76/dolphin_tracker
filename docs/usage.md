# Using Dolphin Tracker

This guide assumes the software, its dependencies, model weights, and configuration are already available. Installation and configuration instructions are planned separately. Commands below are run from the repository root, with the appropriate environment activated. Replace example paths and values with your own; quote paths containing spaces.

> **Draft:** Items marked **Review needed** require clarification before this guide is finalized.

## 1. Prepare input

Make the video accessible on the machine running the tracker. If you have a corresponding drone SRT file and want measurements in meters, make that file accessible as well.

Alternatively, supply a dataset directory containing an `images/` directory of individual frames. The tracking code currently expects `.jpg` images with frame numbers in their filenames, such as `video_000001.jpg`. Pass the dataset directory itself, not its `images/` subdirectory. This follows the same general directory structure as an individual training dataset or dataset split, although extracted video frames do not automatically include training labels. A labeled dataset can also contain `labels/` and `tracks/` for ground truth; see [Ground truth video](#ground-truth-video).

**Review needed:** Document the complete supported dataset, label, and track formats and how to prepare them.

## 2. Run tracking

To track a video and generate an annotated prediction video:

```bash
python track_from_video.py "/path/to/video.mp4" --prediction_video
```

For tracking without an annotated video, omit `--prediction_video`:

```bash
python track_from_video.py "/path/to/video.mp4"
```

For a video file, the program uses FFmpeg to extract individual frames as JPEG images into a dataset directory, then runs tracking and orientation prediction and writes results. If requested, it then generates the prediction video. With the checked-in defaults, `video.mp4` produces frames such as `../data/extracted/video/images/video_000001.jpg`. Frame extraction is automatic for video input; the `--break_apart` flag is not required.

**Important:** The current code does **not** check for an existing dataset and skip extraction automatically. Passing the video file again invokes FFmpeg again, even if the frame directory already exists, and existing numbered frames are overwritten without a prompt. Videos with the same filename stem also share the extracted-frames location, even when they are in different input directories. Existing frames not replaced by the new extraction can remain, and the program does not check FFmpeg's return code, so a failed extraction may leave old or incomplete frames in use. Check the dataset before reusing it.

To reuse a previously extracted dataset without running extraction again, pass its dataset directory as the positional input instead of the video file:

```bash
python track_from_video.py "../data/extracted/video" --prediction_video
```

You can similarly pass another properly formatted dataset directory. Paths above assume the checked-in default storage configuration and that commands are run from the repository root. Long videos and their extracted frames can require substantial time and disk space.

## 3. Find the results

With the checked-in defaults, running from the repository root on `video.mp4` writes results under `../output/tracker/video/` and extracted frames under `../data/extracted/video/images/`. These paths depend on the configured storage and directory settings. Dataset inputs named `train`, `val`, `valid`, or `test` use the parent directory name and split name together for the default output directory. For example, `../data/balanced4/test` uses `../output/tracker/balanced4_test/`.

The output directory can include:

| File | Contents |
| --- | --- |
| `video_output.csv` | Researcher-facing tracking results, including counts, distances, and, when available, orientations and converted measurements. |
| `video_predictions.mp4` | Annotated prediction video, if `--prediction_video` was requested. |
| `video_results.txt`, `video_images_index.txt` | Tracker results and corresponding image index. |
| `video_orientations.txt` | Orientation predictions, when there are detections to process. |
| `args.yaml` | Arguments and selected paths recorded by `track_from_video.py` before tracking. Unspecified options are generally recorded as `null`, rather than the effective defaults. |
| `video_gt.mp4` | Ground truth video, if requested for a suitable dataset. |

Additional evaluation files may be produced when the dataset contains ground truth labels. Output file suffixes and directory names can be changed in the settings.

Specify a different output directory with `--output`:

```bash
python track_from_video.py "/path/to/video.mp4" --prediction_video --output "/path/to/results/run1"
```

With this example, the output directory is `run1` and the output filenames use `run1` rather than `video` as their prefix. Without `--output`, every run of the same video filename stem goes to the same default folder, regardless of changed options, and can overwrite previous results. This default helps avoid accumulating potentially very large outputs. For substantively different runs, specify a distinct output directory for each run. Reusing an output directory can also leave older files that the new run did not regenerate, so its contents may not all belong to the same run. `--output` does not change the extracted-frames location.

### Researcher CSV columns

The CSV generally has one row per tracked dolphin per frame. The available columns depend on input and options, especially whether altitude data and orientation predictions are available. For standard axis-aligned tracking, the main groups are:

| Columns | Meaning |
| --- | --- |
| `FrameIndex`, `FrameID`, `ObjectID` | Zero-based frame index, frame filename stem, and tracker-assigned individual ID. |
| `CenterX_px`, `CenterY_px`, `Width_px`, `Height_px` | Bounding box center and dimensions in pixels. |
| `IndividualCount` | Number of tracked individuals in the frame. |
| `Distances_px`, `MaxDistance_px` | Distances between bounding-box centers, in pixels: a mapping from other object IDs to distances for this individual, and the maximum pairwise distance in the frame. |
| `RelAltitude_m`, `FocalLengthRaw`, `EstAltitude_m` | SRT-derived relative altitude, raw focal length, and estimated altitude. A manual altitude supplies or replaces `EstAltitude_m`; the other two require SRT data. |
| `GSD_cmpx`, `FocalLength_mm` | Ground sampling distance in centimeters per pixel and, when computed by the selected profile mode, focal length in millimeters. |
| `CenterX_m`, `CenterY_m`, `Width_m`, `Height_m`, `Distances_m`, `MaxDistance_m` | Converted position, size, and distance measurements when altitude and a usable profile are provided. |
| `Angle_deg`, `AngleXVal`, `AngleYVal` | Raw orientation prediction and its vector components. |
| `FilteredAngle_deg`, `FilteredAngleXVal`, `FilteredAngleYVal` | Orientation after the 180-degree filtering step. |
| `NeighborFrameObjsPlusMinus25Deg_count`, `NeighborsConsideredForAngleFiltering`, `NeighborWindowStart`, `NeighborWindowEnd`, `ObjectGroupLength` | Diagnostics for angle filtering. The `25` in the first name reflects the configured angle window. |
| `MovingAvgAngleXVal`, `MovingAvgAngleYVal`, `MovingAvgAngle_deg` | Smoothed orientation vector and angle after filtering. |
| `Angles_deg` | Mapping of other object IDs to angular differences from this individual's smoothed orientation in the same frame. |

For example, a run without SRT or manual altitude data can contain pixel, count, distance, and orientation columns but no altitude or meter columns. Orientation columns are added when there are detections to process. The exact column arrangement and contents may vary with software version and input.

**Review needed:** Confirm the scientific interpretation of the angle and position conventions and document the evaluation metrics.

### Recorded run arguments

`track_from_video.py` writes `args.yaml` in the chosen output directory after preparing the input and before starting tracking. A failure during input preparation can therefore occur before it is written. The recorded file includes command-line arguments and selected paths, but `null` values for omitted options do not capture all effective settings; retain the configuration and model versions as well if a run must be reproducible. The lower-level `src/track.py` entry point does not write this argument file.

## 4. Supply altitude and camera information

To calculate measurements in meters, supply a corresponding SRT file or a manual altitude, and use an appropriate drone profile:

```bash
python track_from_video.py "/path/to/video.mp4" --prediction_video \
  --srt "/path/to/video.srt" --drone_config dji_phantom_4_pro_v2
```

The SRT reader expects each subtitle to contain relative altitude (`rel_alt`) and focal length (`focal_len`) fields. It adds the configured estimated starting altitude to the relative altitude. For frames without matching SRT data, the program fills from the closest preceding entry, or a following entry if no preceding entry exists.

If no suitable SRT is available, provide a constant altitude in meters:

```bash
python track_from_video.py "/path/to/video.mp4" --prediction_video \
  --altitude 30 --drone_config dji_phantom_4_pro_v2
```

The manual altitude is applied to the full video. If both `--srt` and `--altitude` are provided, the manual altitude replaces the estimated altitude for conversion; the SRT data can still supply focal length. Some drone profiles require SRT focal-length data even when a manual altitude is provided. Without either altitude source, the program does not add the meter-conversion columns.

Drone profiles are YAML files in `cfg/drones/` by default. They provide camera information used to estimate ground sampling distance (the ground distance represented by a pixel) for conversion to meters. For example, the supplied `dji_phantom_4_pro_v2` profile uses vertical camera field of view, while `dji_mini_3_pro` uses sensor dimensions and focal length from the SRT file; `phantom_focal` uses a fixed focal length. These modes have different data requirements. Give the profile name, with or without `.yaml`, rather than a full path. The checked-in default is `dji_phantom_4_pro_v2` unless settings override it.

The supported calculation methods use different camera statistics, which are not necessarily standardized across manufacturers. Entering published specifications into a profile does not guarantee accurate measurements. In practice, new profiles require manual review and calibration before their results can be considered reliable.

The `--calibration` option supplies a multiplier for the calculated ground sampling distance, overriding the profile's manual calibration factor:

```bash
python track_from_video.py "/path/to/video.mp4" --altitude 30 \
  --drone_config dji_phantom_4_pro_v2 --calibration 1.1
```

See the [drone profile guide](drone-profiles.md) for the planned profile-creation documentation. **Review needed:** Explain how to select or validate a profile and calibration factor, and which SRT files are supported in practice. The altitude and calibration values above are examples, not recommendations.

## Orientation filtering

Orientation predictions can sometimes point approximately 180 degrees away from the animal's likely direction. To reduce these reversals, the program compares each prediction with a window of observations for the same tracked individual. If at least the specified fraction of that window points approximately opposite to the current prediction, it flips the current angle by 180 degrees. It then applies a centered moving average to the filtered orientation vectors to smooth the result. The CSV retains the raw, filtered, and smoothed values.

The default values below have shown the most reliability across different datasets. The options can be overridden in settings or for a run to experiment:

- `--neighbor_window 120` considers up to 120 observations for the same individual, including the current observation. A larger window considers more of the track; a smaller one responds more locally.
- `--angle_window 25` treats neighboring angles less than 25 degrees either side of the opposite direction as opposite: the tolerance is plus or minus 25 degrees, not 25 degrees total. Increasing it widens that tolerance.
- `--angle_threshold 0.6` flips an angle when at least 60% of the observations in the window are opposite. Increasing it requires stronger agreement. Use a fraction above `0.5` and at most `1.0`; values of 50% or less are not supported. The current program does not enforce this range.
- `--moving_avg_window 20` smooths the filtered orientation vectors over 20 observations. Larger windows smooth more; `1` effectively disables averaging.

For example, to use a smaller neighborhood and a shorter smoothing window:

```bash
python track_from_video.py "/path/to/video.mp4" -pv \
  --neighbor_window 60 --moving_avg_window 10 --output "/path/to/results/video_filter_test"
```

These settings are illustrative. Filtering operates on tracked observations, which need not cover every video frame. It groups observations by track ID and does not check the distance between their centers. Consequently, a misassigned observation can affect both the reversal filter and moving average; filtering does not correct track IDs.

## 5. Optional videos

### Prediction video

Use `--prediction_video` (`-pv`) to draw predicted tracks and orientations on the frames. By default, orientation arrows use the filtered, moving-average angle; `--video_raw_angle` (`-vra`) uses the raw predicted angle instead. This changes the video display, not which angles are calculated for the CSV.

Resize the generated video using either a ratio or a target width in pixels:

```bash
python track_from_video.py "/path/to/video.mp4" -pv --resize_ratio 0.5
python track_from_video.py "/path/to/video.mp4" -pv --resize_width 1280
```

Use only one resize option. Resizing affects generated videos, not the input frames used for tracking. The checked-in default ratio is `0.25`; settings can override it. The generated video is written at 30 frames per second.

### Ground truth video

Use `--ground_truth_video` (`-gv`) with a dataset directory, not a video file:

```bash
python track_from_video.py "/path/to/dataset" --ground_truth_video
```

This is generally useful with an already labeled dataset, often as part of retraining or evaluation, rather than ordinary video input. The dataset must contain `images/` and `labels/`; nonempty label files also need corresponding files in `tracks/`. This command still runs tracking before generating the ground truth video. `--prediction_video` and `--ground_truth_video` can be used together. Preparing labeled datasets will be covered in the planned training documentation.

**Review needed:** Document the required ground truth file contents and how to interpret the visualization.

## Command-line reference

Run `python track_from_video.py --help` for the help text for the installed version. Defaults below are from `cfg/settings.yaml` and can be overridden by user settings.

| Argument | Description |
| --- | --- |
| `input_data` | Required positional path to a video file or a dataset directory containing `images/`. |
| `--prediction_video`, `-pv` | Generate an annotated prediction video. |
| `--ground_truth_video`, `-gv` | Generate a ground truth video from a labeled dataset; not supported for video-file input. |
| `--break_apart`, `-b` | Request frame extraction. Video files are currently always extracted, even without this flag; the flag is ignored for a dataset directory. |
| `--srt`, `-srt` | Path to the video's SRT file, used for altitude and focal-length data. |
| `--model`, `-m` | Path to detector model weights. Otherwise, the configured default detector is used. |
| `--orientation_model`, `-om` | Path to orientation model weights. Otherwise, the configured default orientation model is used. |
| `--tracker`, `-t` | Path to a tracker configuration file. Otherwise, the configured default tracker is used. |
| `--drone_config`, `-dc` | Drone profile name in the configured drone-profile directory. |
| `--resize_ratio`, `-rr` | Ratio for generated video dimensions, for example `0.5` for half size. Do not combine with `--resize_width`. |
| `--resize_width`, `-rw` | Target generated-video width in pixels; height is scaled proportionally. Use a width greater than 10. Do not combine with `--resize_ratio`. |
| `--calibration`, `-c` | Calibration multiplier for converting measurements to meters; overrides the profile's manual calibration factor. |
| `--altitude`, `-a` | Constant altitude in meters for the full input, used for conversion to meters. |
| `--output`, `-o` | Output directory for this run. Its name is also used as the output filename prefix. |
| `--neighbor_window`, `-nw` | Number of neighboring observations for each tracked individual considered during 180-degree angle filtering. Default: `120`. |
| `--angle_window`, `-aw` | Angular tolerance on either side of the opposite direction. Default: plus or minus `25` degrees. |
| `--angle_threshold`, `-at` | Fraction of the neighboring window that must be near the opposite direction to flip an angle. Use a value greater than `0.5` and at most `1.0`; the program does not enforce this range. Default: `0.6`. |
| `--moving_avg_window`, `-mw` | Window size for the moving average of orientation vectors after 180-degree filtering. Default: `20`; `1` effectively disables averaging. |
| `--video_raw_angle`, `-vra` | Use raw instead of filtered, averaged orientation angles in the prediction video. |

The checked-in defaults specify a detector weights file, an orientation weights file, and a tracker configuration; those paths and files must be available in the configured environment. See `cfg/settings.yaml` for the current paths.

**Review needed:** Provide guidance on choosing model and tracker files.
