# Damage Detection Data

This folder holds the dataset used by `notebooks/02_damage_training.ipynb`.

## Public Dataset (Automatic)

The notebook automatically downloads the public `cvtechniques/PackageDamage` dataset (~2,787 images, binary `damaged` / `normal` classes in YOLO format) from Hugging Face using `huggingface_hub` (no API key required) into `data/damage/hf_package_damage/`.

## Adding Self-Shot Photos

1. Photograph your own intact and damaged boxes.
2. Upload and label them in Roboflow with binary classes (`damaged`, `normal`).
3. Export the dataset in **YOLOv11** format.
4. Unzip and place the exported folder (containing `train/`, `valid/`, or `images/` and `labels/`) into `data/damage/self_shot/`.
5. Re-run the dataset preparation cell in `notebooks/02_damage_training.ipynb`. It will automatically merge both the public dataset and your self-shot dataset into `data/damage/data.yaml` (70% train / 15% val / 15% test) with no code changes required.
