import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign, box_iou
from torchvision.transforms import functional as TF

# =====================================================================
#  CHANGE ONLY THIS LINE to switch model:
#     "dinov2_vits14"  -> DINOv2-Small (21M backbone params, 384-dim)
#     "dinov2_vitb14"  -> DINOv2-Base  (86M backbone params, 768-dim)
# =====================================================================
MODEL = "dinov2_vitb14"

# ---- dataset & training settings (matches train_yolo.py) ------------
DATA = "datasets/data.yaml"
DATA_TAG = "brackish"
PROJECT = "GeoFish_Runs"
EPOCHS = 30
IMGSZ = 644           # divisible by DINOv2 patch size 14 (46 x 14 = 644)
BATCH = 4             # increase to 8 for dinov2_vits14 if VRAM allows; keep 4 for vitb14
WORKERS = 4
FREEZE_EPOCHS = 5     # warm up detection head first, then fine-tune full DINOv2 backbone
LR_HEAD = 1e-4
LR_BACKBONE = 1e-5
SEED = 42


# ---------------------------------------------------------------
# YOLO-format Dataset Loader (reads train / valid / test from data.yaml)
# ---------------------------------------------------------------
def resolve_split_dir(yaml_path: Path, split_value: str) -> Path:
    p = Path(split_value)
    if p.is_absolute():
        return p
    cand1 = (yaml_path.parent / p).resolve()
    if cand1.exists():
        return cand1
    return p.resolve()


class YOLODetectionDataset(Dataset):
    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, img_dir: Path, augment: bool = False):
        self.img_dir = Path(img_dir)
        self.label_dir = self.img_dir.parent / "labels"
        self.augment = augment
        self.images = sorted(
            p for p in self.img_dir.iterdir() if p.suffix.lower() in self.VALID_EXTS
        )
        if not self.images:
            raise FileNotFoundError(f"No images found in {self.img_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes, labels = [], []
        lbl_path = self.label_dir / f"{img_path.stem}.txt"
        if lbl_path.is_file():
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1 = max(0.0, (cx - bw / 2.0) * w)
                    y1 = max(0.0, (cy - bh / 2.0) * h)
                    x2 = min(float(w), (cx + bw / 2.0) * w)
                    y2 = min(float(h), (cy + bh / 2.0) * h)
                    if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                        boxes.append([x1, y1, x2, y2])
                        # Faster R-CNN reserves class 0 for background
                        labels.append(cls_id + 1)

        img_tensor = TF.to_tensor(img)

        if self.augment and random.random() < 0.5:
            img_tensor = TF.hflip(img_tensor)
            if boxes:
                boxes = [[w - x2, y1, w - x1, y2] for x1, y1, x2, y2 in boxes]

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
        }
        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


# ---------------------------------------------------------------
# DINOv2 Backbone Wrapper for Faster R-CNN
# ---------------------------------------------------------------
class DINOv2Backbone(nn.Module):
    def __init__(self, arch: str):
        super().__init__()
        self.vit = torch.hub.load("facebookresearch/dinov2", arch)
        self.patch_size = 14
        self.out_channels = self.vit.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        hp = (h + pad_h) // self.patch_size
        wp = (w + pad_w) // self.patch_size

        feats = self.vit.forward_features(x)["x_norm_patchtokens"]
        # (B, H_p * W_p, C) -> (B, C, H_p, W_p)
        return feats.permute(0, 2, 1).contiguous().view(x.shape[0], self.out_channels, hp, wp)


def build_detector(arch: str, num_classes: int, imgsz: int) -> FasterRCNN:
    backbone = DINOv2Backbone(arch)
    anchor_generator = AnchorGenerator(
        sizes=((16, 32, 64, 128, 256),),
        aspect_ratios=((0.5, 1.0, 2.0),),
    )
    roi_pooler = MultiScaleRoIAlign(
        featmap_names=["0"],
        output_size=7,
        sampling_ratio=2,
    )
    return FasterRCNN(
        backbone=backbone,
        num_classes=num_classes + 1,  # +1 for background
        min_size=imgsz,
        max_size=imgsz,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
    )


# ---------------------------------------------------------------
# mAP@50 Evaluation (pure PyTorch/NumPy, no pycocotools needed)
# ---------------------------------------------------------------
def compute_ap(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_map50(model, loader, device, num_classes: int, iou_thresh: float = 0.50):
    model.eval()
    preds_by_cls = {c: [] for c in range(1, num_classes + 1)}
    gts_by_cls = {c: {} for c in range(1, num_classes + 1)}
    gt_counts = {c: 0 for c in range(1, num_classes + 1)}

    img_counter = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            img_id = img_counter
            img_counter += 1

            gt_boxes = tgt["boxes"]
            gt_labels = tgt["labels"]
            for c in range(1, num_classes + 1):
                c_boxes = gt_boxes[gt_labels == c]
                if len(c_boxes):
                    gts_by_cls[c][img_id] = {
                        "boxes": c_boxes,
                        "matched": torch.zeros(len(c_boxes), dtype=torch.bool),
                    }
                    gt_counts[c] += len(c_boxes)

            p_boxes = out["boxes"].cpu()
            p_scores = out["scores"].cpu()
            p_labels = out["labels"].cpu()
            for box, score, cls in zip(p_boxes, p_scores, p_labels):
                c = int(cls.item())
                if c in preds_by_cls:
                    preds_by_cls[c].append((float(score.item()), img_id, box))

    aps = []
    for c in range(1, num_classes + 1):
        if gt_counts[c] == 0:
            continue
        preds = sorted(preds_by_cls[c], key=lambda x: x[0], reverse=True)
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)

        for i, (_, img_id, box) in enumerate(preds):
            entry = gts_by_cls[c].get(img_id)
            if entry is None:
                fp[i] = 1.0
                continue
            ious = box_iou(box.unsqueeze(0), entry["boxes"])[0]
            best_iou, best_j = ious.max(0)
            if best_iou.item() >= iou_thresh and not entry["matched"][best_j]:
                tp[i] = 1.0
                entry["matched"][best_j] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / max(gt_counts[c], 1)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps.append(compute_ap(recalls, precisions))

    return float(np.mean(aps)) if aps else 0.0


# ---------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------
def train_detector():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    yaml_path = Path(DATA).resolve()
    if not yaml_path.is_file():
        sys.exit(f"[ERROR] {yaml_path} not found.")

    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names", {0: "fish"})
    num_classes = len(names)

    train_dir = resolve_split_dir(yaml_path, cfg["train"])
    val_dir = resolve_split_dir(yaml_path, cfg["val"])
    test_dir = resolve_split_dir(yaml_path, cfg["test"]) if cfg.get("test") else None

    train_ds = YOLODetectionDataset(train_dir, augment=True)
    val_ds = YOLODetectionDataset(val_dir, augment=False)
    test_ds = YOLODetectionDataset(test_dir, augment=False) if test_dir and test_dir.is_dir() else None

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Model: FasterRCNN + {MODEL} | Classes: {num_classes} ({names})")
    print(f"Splits -> Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds) if test_ds else 0}")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=WORKERS,
                              pin_memory=pin, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS,
                            pin_memory=pin, collate_fn=collate_fn)
    test_loader = (
        DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS,
                   pin_memory=pin, collate_fn=collate_fn)
        if test_ds is not None
        else None
    )

    save_dir = Path(PROJECT).resolve() / f"{MODEL}_fasterrcnn_{DATA_TAG}"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pth"

    model = build_detector(MODEL, num_classes, IMGSZ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def make_optimizer(freeze_backbone: bool):
        for p in model.backbone.parameters():
            p.requires_grad = not freeze_backbone
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        if freeze_backbone:
            return torch.optim.AdamW(head_params, lr=LR_HEAD, weight_decay=1e-4)
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": LR_BACKBONE},
                {"params": head_params, "lr": LR_HEAD},
            ],
            weight_decay=1e-4,
        )

    optimizer = make_optimizer(freeze_backbone=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(FREEZE_EPOCHS, 1))
    best_map = -1.0

    print(f"\n--- Phase 1: warming up Faster R-CNN head ({FREEZE_EPOCHS} epochs) ---")
    for epoch in range(1, EPOCHS + 1):
        if epoch == FREEZE_EPOCHS + 1:
            print(f"\n--- Phase 2: fine-tuning full {MODEL} + Faster R-CNN ---")
            optimizer = make_optimizer(freeze_backbone=False)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(EPOCHS - FREEZE_EPOCHS, 1), eta_min=1e-7
            )

        model.train()
        if epoch <= FREEZE_EPOCHS:
            model.backbone.eval()

        t0 = time.time()
        total_loss = 0.0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / max(len(train_loader), 1)
        val_map50 = evaluate_map50(model, val_loader, device, num_classes)
        dt = time.time() - t0

        marker = ""
        if val_map50 > best_map:
            best_map = val_map50
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": MODEL,
                    "num_classes": num_classes,
                    "names": names,
                    "imgsz": IMGSZ,
                    "val_map50": best_map,
                    "epoch": epoch,
                },
                best_path,
            )
            marker = "  <- best"

        print(f"[{epoch:02d}/{EPOCHS:02d}] loss {avg_loss:.4f} | val mAP@50 {val_map50 * 100:5.2f}% | {dt:.1f}s{marker}")

    print(f"\nBest Val mAP@50: {best_map * 100:.2f}% (saved to {best_path})")

    if test_loader is not None:
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_map50 = evaluate_map50(model, test_loader, device, num_classes)
        print(f"[HELD-OUT TEST] {MODEL} + Faster R-CNN -> Test mAP@50: {test_map50 * 100:.2f}%")


if __name__ == "__main__":
    train_detector()