# GeoFish

**A modular two-stage framework for underwater fish detection, multi-object tracking, and fine-grained species recognition.**

GeoFish keeps *finding* fish separate from *naming* them. Stage 1 is a class-agnostic fish detector with a BoT-SORT tracker. Stage 2 is a species classifier that runs on padded crops of each detection. Because the two stages are independent, you can swap the detector or retrain the classifier for a new set of species without touching the other half.

It ships in two forms:

- a **self-hosted web console** (FastAPI + a single-page UI) for images and video, and
- an **offline suite** (`run_geofish.py`) with a live density-heatmap dashboard, CSV logging, labeled-folder evaluation, and a headless detector comparison.

---

## Features

- **Swappable detectors.** Drop any `.pt` (Ultralytics YOLO) or `.pth` (DINOv2 Faster R-CNN) file into `models/detectors/` and it appears in the UI and CLI automatically.
- **Swappable classifiers.** Drop any supported `.pth` checkpoint into `models/classifiers/`. Class names and architecture are read from the checkpoint, so label order never depends on folder sorting.
- **Uncertainty gating.** Low-confidence or low-margin predictions are labeled *Unsure* instead of forced into a species.
- **Tracking with temporal smoothing.** A tuned BoT-SORT config (`custom_tracker.yaml`) plus a per-track voting window removes single-frame label flicker.
- **Top-3 predictions** per fish in the web console.
- **Live analytics** in the offline dashboard: spatial density heatmap, rolling population curve, and a taxonomic CSV log.
- **Memory-friendly registries.** Models load on demand and are held in a small LRU cache; each video stream gets its own isolated detector instance so tracker state never leaks between streams.

## Repository layout

```
.
├── server.py                # FastAPI backend (web console)
├── index.html               # Single-page UI served by server.py
├── run_geofish.py           # Offline CLI / dashboard suite
├── evaluate_detectors.py    # Detector benchmark (mAP, precision, recall, FPS) + plots
├── geofish_core.py          # Classifier builders/loader, thresholds, inference helper
├── detector_registry.py     # Detector discovery, loading, LRU cache (YOLO + DINOv2 Faster R-CNN)
├── classifier_registry.py   # Classifier discovery and LRU cache
├── custom_tracker.yaml      # BoT-SORT configuration
├── requirements.txt
└── models/                  # not tracked, see "Model weights"
    ├── detectors/           # *.pt, *.pth
    └── classifiers/         # *.pth
```

## Installation

Requires **Python 3.10 or newer**. A CUDA GPU is optional but strongly recommended for video.

```bash
git clone https://github.com/adysh/GeoFish.git
cd GeoFish

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

The offline suite and the benchmark script also import a few packages that are not needed by the web server:

```bash
pip install matplotlib pandas pyyaml openpyxl
```

> **Note:** the first time you load a DINOv2 detector, `torch.hub` downloads the backbone from `facebookresearch/dinov2`, so an internet connection is needed once.

## Model weights

Weights are not stored in this repository. Place them in these folders (the file name without extension becomes the model ID):

| Folder | Accepted files | Example IDs |
|---|---|---|
| `models/detectors/` | `*.pt` (YOLO), `*.pth` (DINOv2 Faster R-CNN) | `yolov8s`, `yolo11m`, `yolo12s`, `dinov2_s`, `dinov2_b` |
| `models/classifiers/` | `*.pth` | `mobilenetv3`, `resnet50`, `efficientnetv2_s`, `convnext_s` |

Defaults are `yolo11m` for the detector and `efficientnetv2_s` for the classifier. If a default is missing, the first available model is used.

A classifier checkpoint must be a PyTorch dict containing:

| Key | Required | Meaning |
|---|---|---|
| `model_state_dict` | yes | trained weights |
| `classes` | yes | ordered list of class names (used verbatim) |
| `arch` | no | `mobilenet_v3_large` (default), `resnet50`, `efficientnet_v2_s`, or `convnext_small` |
| `num_classes`, `img_size`, `dropout`, `mean`, `std` | no | defaults: `len(classes)`, 224, 0.4, ImageNet mean/std |

Classes named `empty`, `unrecognised`, or `unrecognized` are treated as non-species and never counted.

<!-- TODO: add a download link or release asset for your trained weights here. -->

## Usage

### Web console

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000>. From the UI you can:

- pick any detector and classifier found in `models/`,
- **Image tab:** upload an image and run the full pipeline (detect, then classify) or classify the whole image directly, with an adjustable detection confidence,
- **Video tab:** upload a video and watch the annotated live stream with per-species counts, active fish, and an *Unsure* counter.

### Offline suite

Run with no arguments for an interactive menu, or use flags:

```bash
python run_geofish.py                                  # interactive menu
python run_geofish.py --mode 1 --classifier convnext_s
python run_geofish.py --mode 2 --model dinov2_s --classifier efficientnetv2_s --video fish_video.mp4
python run_geofish.py --mode 4 --classifier resnet50 --video fish_video.mp4 --max-frames 400
```

| Mode | What it does |
|---|---|
| `1` | Test a single image or a whole folder of images with a classifier |
| `2` | Live video pipeline with a spatial density heatmap and rolling population curve; writes a taxonomic CSV log and a recorded output video |
| `3` | Evaluate a labeled folder (one sub-folder per species) and report accuracy |
| `4` | Compare detectors on one video, headless; writes `model_comparison.csv` |

| Flag | Description |
|---|---|
| `--mode {1,2,3,4}` | Which module to run |
| `--model` | Detector ID, a path to a `.pt`/`.pth`, or (mode 4) a comma-separated list of IDs |
| `--classifier` | Classifier ID or a path to a `.pth` |
| `--video` | Video file (default `fish_video.mp4`) |
| `--imgsz` | Detector inference size (default: the size it was trained at) |
| `--loop` | Loop the video (mode 2) |
| `--max-frames` | Frames per detector in mode 4 (default 600) |

Mode 2 writes `fish_taxonomic_log_<detector>_<classifier>.csv` and `recorded_pipeline_output_<detector>_<classifier>.mp4` to the working directory.

### Detector benchmarking

`evaluate_detectors.py` evaluates every detector in `models/detectors/` on a labeled test set (YOLO-format labels) and exports a CSV, a styled Excel workbook, and a scaling plot.

```bash
python evaluate_detectors.py --data datasets/data.yaml
# or point straight at a test images folder
python evaluate_detectors.py --test-dir path/to/test/images
# rebuild the Excel + plot from an existing CSV without re-running inference
python evaluate_detectors.py --plot-only
```

## Datasets
- **Stage 1 (detection):** a single-class underwater fish detection dataset (1,891 labeled images, YOLO format).
- **Stage 2 (classification):** a 15-species subset of **MEDFISH101**, filtered and split with MD5 hash grouping so near-duplicate images cannot leak between training and validation.
