"""
detector_registry.py
--------------------
Finds every detector weights file in models/detectors/:
  - *.pt   -> Ultralytics YOLO
  - *.pth  -> Faster R-CNN with DINOv2 backbone (dinov2_s.pth, dinov2_b.pth)

Both expose the same .predict() and .track() interface so server.py and
run_geofish.py work without any model-specific branching.
"""
import gc
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign, box_iou, nms
from torchvision.transforms import functional as TF

DEFAULT_IMGSZ = 640

CUSTOM_LABELS = {
    "dinov2_s": "DINOv2-Small (Faster R-CNN)",
    "dinov2_b": "DINOv2-Base (Faster R-CNN)",
}


def make_label(name: str) -> str:
    if name in CUSTOM_LABELS:
        return CUSTOM_LABELS[name]
    if name.startswith("yolov"):
        return "YOLOv" + name[5:]
    if name.startswith("yolo"):
        return "YOLO" + name[4:]
    return name


# ---------------------------------------------------------------
# DINOv2 + Faster R-CNN Adapter (YOLO-compatible interface)
# ---------------------------------------------------------------
class _BoxesAdapter:
    def __init__(self, xyxy: torch.Tensor, conf: torch.Tensor, ids: torch.Tensor | None = None):
        self.xyxy = xyxy
        self.conf = conf
        self.id = ids

    def __len__(self):
        return int(self.xyxy.shape[0])


class _DINOv2Backbone(nn.Module):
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
        return feats.permute(0, 2, 1).contiguous().view(x.shape[0], self.out_channels, hp, wp)


class DINOv2DetectorAdapter:
    """Drop-in replacement for Ultralytics YOLO supporting .predict() and .track()."""

    def __init__(self, ckpt_path: Path, device: torch.device | None = None):
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)

        arch = ckpt.get("arch", "dinov2_vits14")
        num_classes = int(ckpt.get("num_classes", 1))
        imgsz = int(ckpt.get("imgsz", 644))
        self.overrides = {"imgsz": imgsz}

        backbone = _DINOv2Backbone(arch)
        anchor_gen = AnchorGenerator(
            sizes=((16, 32, 64, 128, 256),),
            aspect_ratios=((0.5, 1.0, 2.0),),
        )
        roi_pool = MultiScaleRoIAlign(featmap_names=["0"], output_size=7, sampling_ratio=2)
        self.model = FasterRCNN(
            backbone=backbone,
            num_classes=num_classes + 1,
            min_size=imgsz,
            max_size=imgsz,
            rpn_anchor_generator=anchor_gen,
            box_roi_pool=roi_pool,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

        # Simple IoU tracker state for .track()
        self._next_id = 1
        self._tracks = {}  # tid -> {"box": Tensor[4], "missed": int}
        self._predictor = None

    @property
    def predictor(self):
        return self._predictor

    @predictor.setter
    def predictor(self, val):
        self._predictor = val
        if val is None:
            self._tracks.clear()
            self._next_id = 1

    @torch.no_grad()
    def _infer(self, bgr: np.ndarray, conf: float = 0.25, iou: float = 0.50, max_det: int = 300):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = TF.to_tensor(rgb).to(self.device)
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            out = self.model([tensor])[0]

        boxes = out["boxes"].float().cpu()
        scores = out["scores"].float().cpu()
        keep = scores >= conf
        boxes, scores = boxes[keep], scores[keep]

        if len(boxes):
            keep_nms = nms(boxes, scores, iou)[:max_det]
            boxes, scores = boxes[keep_nms], scores[keep_nms]
        return boxes, scores

    def predict(self, bgr, conf=0.25, iou=0.50, imgsz=None, max_det=300, verbose=False, **kwargs):
        boxes, scores = self._infer(bgr, conf=conf, iou=iou, max_det=max_det)
        return [SimpleNamespace(boxes=_BoxesAdapter(boxes, scores, None))]

    def track(self, bgr, conf=0.18, iou=0.50, imgsz=None, max_det=300, persist=True, tracker=None, verbose=False, **kwargs):
        if not persist:
            self._tracks.clear()
            self._next_id = 1

        boxes, scores = self._infer(bgr, conf=conf, iou=iou, max_det=max_det)
        if len(boxes) == 0:
            for t in list(self._tracks):
                self._tracks[t]["missed"] += 1
                if self._tracks[t]["missed"] > 15:
                    del self._tracks[t]
            return [SimpleNamespace(boxes=_BoxesAdapter(boxes, scores, torch.zeros((0,), dtype=torch.int64)))]

        assigned_ids = torch.zeros((len(boxes),), dtype=torch.int64)
        matched_tracks = set()

        if self._tracks:
            track_ids = list(self._tracks.keys())
            track_boxes = torch.stack([self._tracks[t]["box"] for t in track_ids])
            iou_mat = box_iou(boxes, track_boxes)

            for i in range(len(boxes)):
                best_iou, best_j = iou_mat[i].max(0)
                tid = track_ids[best_j.item()]
                if best_iou.item() >= 0.30 and tid not in matched_tracks:
                    assigned_ids[i] = tid
                    matched_tracks.add(tid)
                    self._tracks[tid] = {"box": boxes[i], "missed": 0}

        for i in range(len(boxes)):
            if assigned_ids[i] == 0:
                tid = self._next_id
                self._next_id += 1
                assigned_ids[i] = tid
                self._tracks[tid] = {"box": boxes[i], "missed": 0}

        for tid in list(self._tracks):
            if tid not in matched_tracks and tid not in assigned_ids.tolist():
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > 15:
                    del self._tracks[tid]

        return [SimpleNamespace(boxes=_BoxesAdapter(boxes, scores, assigned_ids))]


def load_detector(path: Path):
    """Loads either a YOLO (.pt) or DINOv2 Faster R-CNN (.pth) detector."""
    path = Path(path)
    if path.suffix.lower() == ".pth":
        return DINOv2DetectorAdapter(path)
    from ultralytics import YOLO
    return YOLO(str(path))


# ---------------------------------------------------------------
# Registry
# ---------------------------------------------------------------
class DetectorRegistry:
    def __init__(self, folder, default=None, max_cached=3, imgsz_override=None):
        self.folder = Path(folder)
        if self.folder.is_dir():
            files = sorted(
                p for p in self.folder.iterdir() if p.suffix.lower() in {".pt", ".pth"}
            )
            self.paths = {p.stem: p for p in files}
        else:
            self.paths = {}
        self.default = default if default in self.paths else next(iter(self.paths), None)
        self.max_cached = max(1, int(max_cached))
        self.imgsz_override = dict(imgsz_override or {})
        self._cache = OrderedDict()
        self._guard = threading.Lock()

    @property
    def empty(self):
        return not self.paths

    def ids(self):
        return list(self.paths)

    def resolve(self, name=None):
        name = name or self.default
        if name not in self.paths:
            raise KeyError(name)
        return name

    def describe(self):
        return [
            {
                "id": n,
                "label": make_label(n),
                "size_mb": round(p.stat().st_size / 1e6, 1),
                "loaded": n in self._cache,
                "default": n == self.default,
            }
            for n, p in self.paths.items()
        ]

    def _imgsz(self, name, model):
        if name in self.imgsz_override:
            return int(self.imgsz_override[name])
        try:
            v = model.overrides.get("imgsz", DEFAULT_IMGSZ)
            if isinstance(v, (list, tuple)):
                v = max(v)
            v = int(v)
            return v if v > 0 else DEFAULT_IMGSZ
        except Exception:
            return DEFAULT_IMGSZ

    def _load(self, name):
        model = load_detector(self.paths[name])
        return model, self._imgsz(name, model)

    def get(self, name=None):
        name = self.resolve(name)
        dropped = False
        with self._guard:
            entry = self._cache.get(name)
            if entry is None:
                model, imgsz = self._load(name)
                entry = {"id": name, "model": model, "imgsz": imgsz, "lock": threading.Lock()}
                self._cache[name] = entry
            self._cache.move_to_end(name)
            while len(self._cache) > self.max_cached:
                self._cache.popitem(last=False)
                dropped = True
        if dropped:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return entry

    def fresh(self, name=None):
        name = self.resolve(name)
        model, imgsz = self._load(name)
        return name, model, imgsz