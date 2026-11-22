# Damage Detection Data

This folder holds the dataset used by `notebooks/02_damage_training.ipynb`.

## Public Roboflow Universe Datasets (Automatic)

`notebooks/02_damage_training.ipynb` downloads the two source datasets from Roboflow Universe using the Roboflow Python SDK (after you paste your Roboflow API key into `ROBOFLOW_API_KEY` at the top of the notebook):
- `nani-tmzf6/package-detection-5ozpr` (latest version, YOLOv11 format)
- `roboflow-ngkro/package-detection-e1ssd` (latest version, YOLOv11 format)

Both sets are merged and standardized to binary classes:
- `Box`, `Package` -> `normal` (class `1`)
- `Box_broken`, `Open_package`, `damaged` -> `damaged` (class `0`)

## Adding Self-Shot Photos

1. Photograph your own intact and damaged boxes.
2. Upload and label them in Roboflow with binary classes (`damaged`, `normal`).
3. Export the dataset in **YOLOv11** format.
4. Unzip and place the exported folder into `data/damage/self_shot/`.
5. Re-run the dataset preparation cell in `notebooks/02_damage_training.ipynb`. It will merge the Roboflow Universe sets and your self-shot dataset into `data/damage/data.yaml` (70% train / 15% val / 15% test).
