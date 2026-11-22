# Dimensioner Data

Drop your test box photos (`.jpg` or `.png`) into this folder (`data/dimensioner/`).

## Photo Requirements

- Place a standard US letter-size sheet of paper (`8.5 x 11 in` / `21.59 x 27.94 cm`) flat on the floor next to the box, clearly visible in the same frame.
- Use good contrast between the white paper and the floor so the reference rectangle is easy to detect.
- Capture the box from an elevated angle where both the top/footprint and at least one vertical face are visible.

## Ground Truth File

1. Copy `ground_truth_template.csv` to `ground_truth.csv` in this directory.
2. **Important:** The two rows in `ground_truth_template.csv` (`EXAMPLE_box_01.jpg`, `EXAMPLE_box_02.png`) are placeholder examples only. You MUST replace them with your real tape-measure measurements in centimeters before running the evaluation section in `notebooks/01_dimensioner.ipynb`.

Columns:
- `image`: filename of the photo in `data/dimensioner/` (for example, `box_01.jpg`)
- `true_length_cm`: longest horizontal dimension in cm
- `true_width_cm`: shorter horizontal dimension in cm
- `true_height_cm`: vertical height in cm
