import argparse
import csv
import gc
import math
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from torchvision.ops import box_iou

from detector_registry import load_detector

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Exact Figure 3 color palette (plus steel blue for a 4th family)
FAMILY_COLORS = {
    "YOLO11": "#d4bd58",   # warm gold
    "DINOv2": "#c85a6e",   # dusty rose
    "YOLOv8": "#3caea3",   # teal
    "YOLO12": "#4e79a7",   # steel blue
    "Other":  "#7f7f7f",
}

DISPLAY_LABELS = {
    "yolov8s": "YOLOv8-s",
    "yolov8m": "YOLOv8-m",
    "yolo11s": "YOLO11-s",
    "yolo11m": "YOLO11-m",
    "yolo12s": "YOLO12-s",
    "yolo12m": "YOLO12-m",
    "dinov2_s": "DINOv2-S",
    "dinov2_b": "DINOv2-B",
}


def detect_family(stem: str) -> str:
    s = stem.lower()
    if s.startswith("yolov8"):
        return "YOLOv8"
    if s.startswith("yolo11"):
        return "YOLO11"
    if s.startswith("yolo12"):
        return "YOLO12"
    if s.startswith("dinov2"):
        return "DINOv2"
    return "Other"


def resolve_test_dir(data_yaml: Path | None, test_dir_arg: str | None) -> Path:
    if test_dir_arg:
        p = Path(test_dir_arg).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Test directory not found: {p}")
        return p

    if not data_yaml or not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml not found at '{data_yaml}'. Pass --test-dir or --data.")

    with open(data_yaml, "r") as f:
        cfg = yaml.safe_load(f)

    split = cfg.get("test") or cfg.get("val")
    if not split:
        raise ValueError("Neither 'test' nor 'val' key found in data.yaml.")

    p = Path(split)
    if p.is_absolute():
        return p
    cand = (data_yaml.parent / p).resolve()
    return cand if cand.is_dir() else p.resolve()


def load_test_samples(img_dir: Path):
    """Returns list of (img_path, gt_boxes_tensor[N, 4]) in pixel xyxy coordinates."""
    label_dir = img_dir.parent / "labels"
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in VALID_EXTS)
    if not img_paths:
        raise FileNotFoundError(f"No images found in {img_dir}")

    samples = []
    for p in img_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        boxes = []
        lbl_path = label_dir / f"{p.stem}.txt"
        if lbl_path.is_file():
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1 = max(0.0, (cx - bw / 2.0) * w)
                    y1 = max(0.0, (cy - bh / 2.0) * h)
                    x2 = min(float(w), (cx + bw / 2.0) * w)
                    y2 = min(float(h), (cy + bh / 2.0) * h)
                    if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                        boxes.append([x1, y1, x2, y2])
        gt_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        samples.append((p, gt_t))
    return samples


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_detection_metrics(all_preds, all_gts, conf_op=0.25):
    """
    Class-agnostic fish detection metrics:
      - mAP@50 (%)
      - mAP@50-95 (%) across IoU 0.50:0.05:0.95
      - Precision, Recall, F1 (%) at operating confidence `conf_op` and IoU 0.50
    """
    total_gt = sum(len(g) for g in all_gts)
    if total_gt == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    flat_preds = []
    for img_id, (boxes, scores) in enumerate(all_preds):
        for b, s in zip(boxes, scores):
            flat_preds.append((float(s), img_id, b))
    flat_preds.sort(key=lambda x: x[0], reverse=True)

    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps = []

    for iou_th in iou_thresholds:
        matched = [torch.zeros(len(g), dtype=torch.bool) for g in all_gts]
        tp = np.zeros(len(flat_preds), dtype=np.float32)
        fp = np.zeros(len(flat_preds), dtype=np.float32)

        for i, (_, img_id, box) in enumerate(flat_preds):
            gt_boxes = all_gts[img_id]
            if len(gt_boxes) == 0:
                fp[i] = 1.0
                continue
            ious = box_iou(box.unsqueeze(0), gt_boxes)[0]
            best_iou, best_j = ious.max(0)
            if best_iou.item() >= iou_th and not matched[img_id][best_j]:
                tp[i] = 1.0
                matched[img_id][best_j] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / total_gt
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps.append(compute_ap(recalls, precisions))

    map50 = aps[0] * 100.0
    map50_95 = float(np.mean(aps)) * 100.0

    # Operating point Precision / Recall / F1 at conf >= conf_op, IoU >= 0.50
    matched_op = [torch.zeros(len(g), dtype=torch.bool) for g in all_gts]
    tp_op = fp_op = 0
    for score, img_id, box in flat_preds:
        if score < conf_op:
            break
        gt_boxes = all_gts[img_id]
        if len(gt_boxes) == 0:
            fp_op += 1
            continue
        ious = box_iou(box.unsqueeze(0), gt_boxes)[0]
        best_iou, best_j = ious.max(0)
        if best_iou.item() >= 0.50 and not matched_op[img_id][best_j]:
            tp_op += 1
            matched_op[img_id][best_j] = True
        else:
            fp_op += 1

    prec = (tp_op / max(tp_op + fp_op, 1)) * 100.0
    rec = (tp_op / total_gt) * 100.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return map50, map50_95, prec, rec, f1


def count_parameters(detector) -> int:
    # Works for both Ultralytics YOLO (detector.model) and DINOv2DetectorAdapter (detector.model)
    return int(sum(p.numel() for p in detector.model.parameters()))


def evaluate_all_detectors(detectors_dir: Path, samples, conf_eval: float, conf_op: float, iou_nms: float):
    files = sorted(p for p in detectors_dir.iterdir() if p.suffix.lower() in {".pt", ".pth"})
    if not files:
        raise FileNotFoundError(f"No .pt or .pth files found in {detectors_dir}")

    all_gts = [gt for _, gt in samples]
    use_cuda = torch.cuda.is_available()
    rows = []

    for fpath in files:
        stem = fpath.stem
        family = detect_family(stem)
        label = DISPLAY_LABELS.get(stem, stem)
        print(f"\n[Eval] Loading {fpath.name} ({family}) ...")

        det = load_detector(fpath)
        params = count_parameters(det)
        size_mb = fpath.stat().st_size / (1024 * 1024)

        # Warmup on first image
        first_img = cv2.imread(str(samples[0][0]))
        for _ in range(3):
            _ = det.predict(first_img, conf=conf_eval, iou=iou_nms, verbose=False)
        if use_cuda:
            torch.cuda.synchronize()

        all_preds = []
        total_time = 0.0
        for img_path, _ in samples:
            bgr = cv2.imread(str(img_path))
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = det.predict(bgr, conf=conf_eval, iou=iou_nms, max_det=300, verbose=False)[0]
            if use_cuda:
                torch.cuda.synchronize()
            total_time += time.perf_counter() - t0

            if res.boxes is not None and len(res.boxes):
                boxes = res.boxes.xyxy.detach().float().cpu()
                scores = res.boxes.conf.detach().float().cpu()
            else:
                boxes = torch.zeros((0, 4), dtype=torch.float32)
                scores = torch.zeros((0,), dtype=torch.float32)
            all_preds.append((boxes, scores))

        map50, map50_95, prec, rec, f1 = compute_detection_metrics(all_preds, all_gts, conf_op=conf_op)
        ms_img = (total_time / max(len(samples), 1)) * 1000.0
        fps = len(samples) / max(total_time, 1e-9)

        row = {
            "model_id": stem,
            "model": label,
            "family": family,
            "params": params,
            "params_M": round(params / 1e6, 2),
            "log2_params": round(math.log2(max(params, 1)), 4),
            "size_MB": round(size_mb, 2),
            "mAP50_%": round(map50, 2),
            "mAP50_95_%": round(map50_95, 2),
            "precision_%": round(prec, 2),
            "recall_%": round(rec, 2),
            "f1_%": round(f1, 2),
            "ms_per_img": round(ms_img, 2),
            "fps": round(fps, 1),
        }
        rows.append(row)
        print(
            f"  -> {label:<12} | {row['params_M']:>6.2f}M (log2={row['log2_params']:.2f}) | "
            f"mAP@50: {row['mAP50_%']:5.2f}% | mAP@50-95: {row['mAP50_95_%']:5.2f}% | "
            f"F1: {row['f1_%']:5.2f}% | {row['fps']:5.1f} FPS"
        )

        del det
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    return rows


# ---------------------------------------------------------------
# Styled Excel Sheet Export (.xlsx) + CSV
# ---------------------------------------------------------------
def save_csv(rows, csv_path: Path):
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved CSV:   {csv_path}")


def save_styled_excel(rows, xlsx_path: Path, test_count: int = 0):
    wb = Workbook()
    ws = wb.active
    ws.title = "Detector Benchmark"

    headers = [
        "Model", "Family", "Parameters (M)", "log2(Params)", "Size (MB)",
        "mAP@50 (%)", "mAP@50-95 (%)", "Precision (%)", "Recall (%)",
        "F1 (%)", "Latency (ms)", "Throughput (FPS)",
    ]
    keys = [
        "model", "family", "params_M", "log2_params", "size_MB",
        "mAP50_%", "mAP50_95_%", "precision_%", "recall_%",
        "f1_%", "ms_per_img", "fps",
    ]
    num_formats = {
        3: "0.00", 4: "0.00", 5: "0.00",
        6: "0.00", 7: "0.00", 8: "0.00", 9: "0.00",
        10: "0.00", 11: "0.00", 12: "0.0",
    }

    # Title banner
    last_col = get_column_letter(len(headers))
    ws.merge_cells(f"A1:{last_col}1")
    title_cell = ws["A1"]
    title_cell.value = "GeoFish Underwater Fish Detection — Model Benchmark"
    title_cell.font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    title_cell.fill = PatternFill("solid", fgColor="1B365D")
    title_cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    # Subtitle metadata
    ws.merge_cells(f"A2:{last_col}2")
    sub_cell = ws["A2"]
    dev_str = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    sub_cell.value = f"Evaluated on {test_count} test images | Device: {dev_str} | Highlighted green = best per metric"
    sub_cell.font = Font(name="Calibri", size=10, italic=True, color="334155")
    sub_cell.fill = PatternFill("solid", fgColor="E2E8F0")
    sub_cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    # Header row (Row 4)
    header_row = 4
    header_fill = PatternFill("solid", fgColor="2C3E50")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    thin_side = Side(border_style="thin", color="CBD5E1")
    med_bottom = Side(border_style="medium", color="1E293B")
    header_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=med_bottom)
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    ws.row_dimensions[header_row].height = 24
    for col_idx, h in enumerate(headers, 1):
        c = ws.cell(row=header_row, column=col_idx, value=h)
        c.font = header_font
        c.fill = header_fill
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = header_border

    # Sort rows by Family then Params ascending
    sorted_rows = sorted(rows, key=lambda r: (r["family"], r["params"]))

    # Find best values for highlighting
    best_max_cols = {"mAP50_%", "mAP50_95_%", "precision_%", "recall_%", "f1_%", "fps"}
    best_min_cols = {"ms_per_img", "size_MB"}
    best_vals = {}
    for k in best_max_cols:
        best_vals[k] = max(r[k] for r in sorted_rows)
    for k in best_min_cols:
        best_vals[k] = min(r[k] for r in sorted_rows)

    zebra_fill = PatternFill("solid", fgColor="F8FAFC")
    white_fill = PatternFill("solid", fgColor="FFFFFF")
    best_fill = PatternFill("solid", fgColor="DCFCE7")
    best_font = Font(name="Calibri", size=11, bold=True, color="166534")
    body_font = Font(name="Calibri", size=11, color="0F172A")

    for i, r in enumerate(sorted_rows):
        excel_row = header_row + 1 + i
        ws.row_dimensions[excel_row].height = 20
        base_fill = zebra_fill if i % 2 == 1 else white_fill

        for col_idx, k in enumerate(keys, 1):
            val = r[k]
            c = ws.cell(row=excel_row, column=col_idx, value=val)
            c.border = cell_border

            is_best = (k in best_vals) and (val == best_vals[k])
            if is_best:
                c.fill = best_fill
                c.font = best_font
            else:
                c.fill = base_fill
                c.font = Font(name="Calibri", size=11, bold=(col_idx == 1), color="0F172A")

            if col_idx in (1, 2):
                c.alignment = Alignment(horizontal="left" if col_idx == 1 else "center", vertical="center")
            else:
                c.alignment = Alignment(horizontal="right", vertical="center")
                c.number_format = num_formats[col_idx]

    # Auto-fit column widths
    for col_idx in range(1, len(headers) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = max(
            len(str(ws.cell(row=r, column=col_idx).value or ""))
            for r in range(header_row, header_row + 1 + len(sorted_rows))
        )
        ws.column_dimensions[col_letter].width = max(max_len + 4, 13)

    ws.freeze_panes = f"A{header_row + 1}"
    wb.save(str(xlsx_path))
    print(f"Saved Excel: {xlsx_path}")


# ---------------------------------------------------------------
# Figure 3-Style Scaling Plot (log2(Params) vs mAP)
# ---------------------------------------------------------------
def plot_figure3_style(rows, out_stem: Path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "font.size": 10,
        "axes.labelsize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.grid": True,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

    fig, ax = plt.subplots(figsize=(10.5, 5.4))

    # Group rows by family
    families = {}
    for r in rows:
        families.setdefault(r["family"], []).append(r)

    family_order = [f for f in ["YOLOv8", "YOLO11", "YOLO12", "DINOv2", "Other"] if f in families]

    all_x, all_y = [], []
    for fam in family_order:
        pts = sorted(families[fam], key=lambda r: r["log2_params"])
        xs = [p["log2_params"] for p in pts]
        y50 = [p["mAP50_%"] for p in pts]
        y95 = [p["mAP50_95_%"] for p in pts]
        color = FAMILY_COLORS.get(fam, "#555555")

        all_x.extend(xs)
        all_y.extend(y50 + y95)

        # Top curve: mAP@50 (square marker, matching FFT in Figure 3)
        ax.plot(xs, y50, color=color, linewidth=2.2, marker="s", markersize=7.5, zorder=3)
        # Lower curve: mAP@50-95 (circle marker, matching LoRA in Figure 3)
        ax.plot(xs, y95, color=color, linewidth=2.2, marker="o", markersize=7.0, zorder=3)

        # Label each model variant cleanly above its mAP@50 point
        rot = 40 if fam.startswith("YOLO") else 12
        for p in pts:
            ax.annotate(
                p["model"],
                xy=(p["log2_params"], p["mAP50_%"]),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center" if rot < 20 else "left",
                va="bottom",
                rotation=rot,
                fontsize=9.5,
                color="#1f2937",
            )

    ax.set_xlabel(r"$\log_2(\text{Number of Parameters})$")
    ax.set_ylabel("Detection mAP (%)")

    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    ax.set_xlim(x_min - 0.6, x_max + 0.8)
    ax.set_ylim(max(0, math.floor((y_min - 5) / 5) * 5), min(100, math.ceil((y_max + 7) / 5) * 5))

    for spine in ax.spines.values():
        spine.set_color("#555555")
        spine.set_linewidth(0.9)

    # Dual legend matching Figure 3 (black metric markers + colored family patches)
    legend_handles = [
        Line2D([0], [0], color="black", marker="s", markersize=6.5, linewidth=1.6, label="mAP@50"),
        Line2D([0], [0], color="black", marker="o", markersize=6.5, linewidth=1.6, label="mAP@50-95"),
    ]
    for fam in family_order:
        legend_handles.append(
            Patch(facecolor=FAMILY_COLORS.get(fam, "#555555"), edgecolor="#333333", linewidth=0.8, label=fam)
        )

    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        fontsize=9.5,
        borderpad=0.6,
    )

    fig.tight_layout()
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved Plot:  {png_path} and {pdf_path}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate all detectors -> styled Excel + Figure 3 scaling plot")
    ap.add_argument("--detectors-dir", default="models/detectors", help="Folder with .pt and .pth detectors")
    ap.add_argument("--data", default="datasets/data.yaml", help="Path to data.yaml")
    ap.add_argument("--test-dir", default=None, help="Optional direct path to test/images folder (overrides data.yaml)")
    ap.add_argument("--conf-eval", type=float, default=0.001, help="Low conf threshold for full PR curve / mAP")
    ap.add_argument("--conf-op", type=float, default=0.25, help="Operating conf threshold for Precision/Recall/F1")
    ap.add_argument("--iou-nms", type=float, default=0.50, help="NMS IoU threshold")
    ap.add_argument("--csv", default="detector_benchmark.csv", help="Output CSV path")
    ap.add_argument("--xlsx", default="detector_benchmark.xlsx", help="Output styled Excel path")
    ap.add_argument("--plot", default="fig_detector_scaling", help="Output plot stem (writes .png and .pdf)")
    ap.add_argument("--plot-only", action="store_true", help="Skip GPU eval; rebuild Excel + plot from existing CSV")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    xlsx_path = Path(args.xlsx)
    plot_stem = Path(args.plot)

    if args.plot_only:
        with open(csv_path, "r", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        rows = []
        for r in raw_rows:
            rows.append({
                "model_id": r["model_id"],
                "model": r["model"],
                "family": r["family"],
                "params": int(float(r["params"])),
                "params_M": float(r["params_M"]),
                "log2_params": float(r["log2_params"]),
                "size_MB": float(r["size_MB"]),
                "mAP50_%": float(r["mAP50_%"]),
                "mAP50_95_%": float(r["mAP50_95_%"]),
                "precision_%": float(r["precision_%"]),
                "recall_%": float(r["recall_%"]),
                "f1_%": float(r["f1_%"]),
                "ms_per_img": float(r["ms_per_img"]),
                "fps": float(r["fps"]),
            })
        test_count = 0
    else:
        test_dir = resolve_test_dir(Path(args.data), args.test_dir)
        print(f"Loading test split from: {test_dir}")
        samples = load_test_samples(test_dir)
        test_count = len(samples)
        print(f"Found {test_count} test images.")

        rows = evaluate_all_detectors(
            Path(args.detectors_dir),
            samples,
            conf_eval=args.conf_eval,
            conf_op=args.conf_op,
            iou_nms=args.iou_nms,
        )
        save_csv(rows, csv_path)

    save_styled_excel(rows, xlsx_path, test_count=test_count)
    plot_figure3_style(rows, plot_stem)


if __name__ == "__main__":
    main()