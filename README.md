# transload-demo

Computer vision prototype for automated 3D box dimensioning, package damage detection, and worker-to-box scan association.

This is a **prototype trained on public plus self-shot data, built over Thanksgiving break 2026**.

## Project Layout

```text
transload-demo/
  README.md
  requirements.txt
  .gitignore
  notebooks/
    01_dimensioner.ipynb
    02_damage_training.ipynb
    03_gaze_association.ipynb
    04_demo.ipynb
  src/
    __init__.py
    dimensioner.py
    damage.py
    gaze.py
  demo/
    app.py
  data/
    dimensioner/
    damage/
    gaze/
  results/
```

## Per-Box Pipeline Order

In `notebooks/04_demo.ipynb` and `demo/app.py`, each uploaded photo is processed in this fixed order:
1. **Segment the box** with pretrained `YOLO11-seg` (`yolo11n-seg.pt`).
2. **Measure L x W x H and DIM weight** (Approach 1: floor-plane perspective rectification from a standard `8.5 x 11 in` letter sheet; DIM weight = `L * W * H in inches / 194`).
3. **Run damage detection** on the cropped box region using the fine-tuned `YOLOv11` damage model (`damaged` vs `normal`).

## How to Run on ICRN

1. Log into ICRN (`https://jupyter.ncsa.illinois.edu/`) and request a PyTorch environment with an A100 GPU slice (20GB VRAM).
2. Open a terminal in JupyterLab, clone this repository, and install dependencies:
   ```bash
   git clone <your-repo-url>
   cd transload-demo
   pip install -r requirements.txt
   # If ICRN raises "ImportError: libGL.so.1" from OpenCV, ensure only headless OpenCV is installed:
   pip uninstall -y opencv-python && pip install opencv-python-headless
   ```
3. Add your real photos, tape measurements, and trial clips to `data/` following each folder's `README.md`.
4. Run the notebooks in order:
   - `notebooks/01_dimensioner.ipynb`: evaluates single-photo box measurement against `data/dimensioner/ground_truth.csv` and writes `results/errors.csv`.
   - `notebooks/02_damage_training.ipynb`: downloads the two Roboflow Universe package damage datasets (`nani-tmzf6/package-detection-5ozpr` and `roboflow-ngkro/package-detection-e1ssd`), standardizes labels to `damaged` / `normal`, optionally merges self-shot Roboflow YOLOv11 exports from `data/damage/self_shot/`, trains `yolo11n.pt` for 50 epochs with checkpoints (`save_period=5` for ICRN's 1-hour disconnect rule), and evaluates on the test split.
   - `notebooks/03_gaze_association.ipynb`: evaluates weighted hand + head + body cue scoring on `data/gaze/trials.csv` and outputs an ablation table.
   - `notebooks/04_demo.ipynb`: runs the end-to-end single-photo demo.
5. Launch the interactive Gradio demo:
   ```bash
   python demo/app.py
   ```

## Honest Limits

- **Occlusion:** Hidden box faces cannot be measured directly from a single view, and a worker face occluded from the camera gives the head-pose cue nothing to work with.
- **Reflective tape:** Specular highlights on packing tape can fragment segmentation masks and interfere with white reference-sheet detection.
- **Non-box shapes out of scope:** Cylinders, soft polybags, and irregular pallets are not supported by the rectangular floor-plane estimator.
- **Head pose is a gaze proxy:** MediaPipe Face Mesh yaw and pitch approximate head orientation, not true eye-gaze direction.
- **One worker only:** The gaze and pose association prototype assumes a single worker in the frame.

## Results

Results go here after the notebooks are run on real ground-truth photos, the ICRN GPU damage training run, and recorded gaze trials.

## Credits & Acknowledgments

This prototype builds on open-source models and public datasets and does not claim them as original work:
- **Ultralytics YOLO11** (`yolo11n-seg.pt`, `yolo11n.pt`) for segmentation and object detection
- **Microsoft MoGe** (`https://github.com/microsoft/moge`) for optional monocular metric depth estimation
- **Google MediaPipe** (Pose and Face Mesh) for body, wrist, and head-pose estimation
- **Hugging Face `cvtechniques/PackageDamage`** pretrained `models/best.pt` weights (MIT license) for out-of-the-box damage inference
- **Roboflow Universe** (`nani-tmzf6/package-detection-5ozpr` and `roboflow-ngkro/package-detection-e1ssd`) for the public package damage training images, and Roboflow for labeling self-shot images in YOLOv11 format
