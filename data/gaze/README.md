# Gaze Association Data

This folder holds short video clips and trial metadata for `notebooks/03_gaze_association.ipynb`.

## Video Clips

Drop short `.mp4` clips into `data/gaze/trials/` (create the `trials/` subfolder if it does not exist yet). Each clip should show one worker scanning one of several visible boxes with a handheld scanner or tap gesture.

## Trials CSV

1. Copy `trials_template.csv` to `trials.csv` in this directory (`data/gaze/trials.csv`).
2. **Important:** Replace the `EXAMPLE_*` rows with your actual recorded trials.

Columns:
- `clip`: filename of the clip inside `data/gaze/trials/` (for example, `trial_01.mp4`)
- `scan_timestamp`: timestamp in seconds when the barcode scan event occurred (ground truth from scanner log)
- `true_target_box`: 0-based index of the scanned box (ordered left-to-right by box center x-coordinate in the frame at `scan_timestamp`)
- `easy`: `true` if the trial is unobstructed / clear head and hand cue, `false` if hard (boxes close together, partial occlusion, or head turned away)
