from pathlib import Path
import sys

import torch
from ultralytics import YOLO

# =====================================================================
#  CHANGE ONLY THIS LINE to switch model:
#
#     "yolo11m.pt"   "yolo12s.pt"   "yolo12m.pt"   -> start from pretrained weights (recommended)
#     "yolo11m.yaml" "yolo12s.yaml" "yolo12m.yaml" -> train from scratch (no pretrained weights)
# =====================================================================
MODEL = "yolov8m.pt"

# ---- everything below stays the same for every model ----------------
DATA = "datasets/data.yaml"   # created by prepare_brackish.py
DATA_TAG = "brackish"                        # added to the run name
PROJECT = "GeoFish_Runs"
EPOCHS = 100
IMGSZ = 640         # Brackish frames are 960x540; 640 is a good speed/accuracy balance
BATCH = 16          # lower to 8 or 4 if you get a CUDA out-of-memory error
PATIENCE = 30       # stop early if validation stops improving for this many epochs


def train_detector():
    if not Path(DATA).is_file():
        sys.exit(f"[ERROR] {DATA} not found.\n"
                 "Run   python prepare_brackish.py   first to build the dataset.")

    cuda = torch.cuda.is_available()
    print(f"CUDA Available: {cuda}")
    if cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    device = 0 if cuda else "cpu"

    stem = Path(MODEL).stem                       # e.g. "yolo11m"
    mode = "scratch" if MODEL.endswith(".yaml") else "pretrained"
    run_name = f"{stem}_{mode}_{DATA_TAG}"        # e.g. "yolo11m_pretrained_brackish"

    print(f"Model: {MODEL}  ({mode})  ->  run name: {run_name}")
    model = YOLO(MODEL)

    print("Starting Stage 1 Detection training...")
    model.train(
        data=str(Path(DATA).resolve()),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=device,
        patience=PATIENCE,
        project=str(Path(PROJECT).resolve()),
        name=run_name,

        # augmentation: keep colour changes small, murky water already varies a lot
        hsv_s=0.3,
        hsv_v=0.3,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        close_mosaic=10,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    print("\nTraining Complete!")
    print(f"Your weights are saved in: {best}")
    print("\nNext: put that path in YOLO_WEIGHTS (server.py) and yolo_weights (run_geofish.py).")


if __name__ == "__main__":
    train_detector()
