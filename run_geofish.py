"""
GeoFish unified suite (offline reference version, multi-detector & multi-classifier).

Folder layout:
    models/classifiers/*.pth                 e.g. convnext_s.pth, efficientnetv2_s.pth, mobilenetv3.pth, resnet50.pth
    models/detectors/*.pt, *.pth             e.g. yolov8s.pt, yolo11m.pt, yolo12s.pt, dinov2_s.pth, dinov2_b.pth
    custom_tracker.yaml                      optional, falls back to bytetrack.yaml

Examples:
    python run_geofish.py
    python run_geofish.py --mode 1 --classifier convnext_s
    python run_geofish.py --mode 2 --model dinov2_s --classifier efficientnetv2_s --video fish_video.mp4
    python run_geofish.py --mode 4 --classifier resnet50 --video fish_video.mp4 --max-frames 400
"""
import argparse
import os
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from detector_registry import load_detector
from geofish_core import (
    BLOCKED_KEYWORDS,
    MIN_CONF,
    MIN_MARGIN,
    NON_SPECIES,
    load_classifier,
    predict_probs,
)

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DETECTOR_EXTS = {".pt", ".pth"}

# --- Folder layout ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DETECTOR_DIR = BASE_DIR / "models" / "detectors"
CLASSIFIER_DIR = BASE_DIR / "models" / "classifiers"
TRACKER_CANDIDATES = [BASE_DIR / "custom_tracker.yaml"]

DEFAULT_DETECTOR = "yolo11m"
DEFAULT_CLASSIFIER = "efficientnetv2_s"
DEFAULT_VIDEO = "fish_video.mp4"
DEFAULT_IMGSZ = 640


# -----------------------------------------------------------
# 1. PATHS, DETECTOR & CLASSIFIER SELECTION
# -----------------------------------------------------------
def find_tracker():
    for p in TRACKER_CANDIDATES:
        if p.is_file():
            return str(p)
    print("[WARN] custom_tracker.yaml not found, falling back to bytetrack.yaml")
    return "bytetrack.yaml"


def discover_detectors():
    """{id: path} for every .pt or .pth file in models/detectors/."""
    if not DETECTOR_DIR.is_dir():
        return {}
    return {
        p.stem: p
        for p in sorted(DETECTOR_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in DETECTOR_EXTS
    }


def discover_classifiers():
    """{id: path} for every .pth file in models/classifiers/."""
    if not CLASSIFIER_DIR.is_dir():
        return {}
    return {p.stem: p for p in sorted(CLASSIFIER_DIR.glob("*.pth"))}


def choose_detector(choice=None):
    """choice = detector id, path to a .pt/.pth file, or None (ask the user). Returns (id, Path)."""
    found = discover_detectors()
    if choice:
        if choice in found:
            return choice, found[choice]
        p = Path(choice)
        if p.is_file():
            return p.stem, p
        raise FileNotFoundError(
            f"Detector '{choice}' not found. Available: {list(found) or 'none (put .pt/.pth files in models/detectors/)'}"
        )
    if not found:
        raise FileNotFoundError(
            f"No detector weights found in {DETECTOR_DIR}. Copy your .pt/.pth files there."
        )
    ids = list(found)
    default = DEFAULT_DETECTOR if DEFAULT_DETECTOR in found else ids[0]
    print("\nAvailable detectors:")
    for n, i in enumerate(ids, 1):
        print(f"  [{n}] {i}{'   (default)' if i == default else ''}")
    raw = input(f"Choose detector (number or name, Enter = {default}): ").strip()
    if not raw:
        return default, found[default]
    if raw.isdigit() and 1 <= int(raw) <= len(ids):
        return ids[int(raw) - 1], found[ids[int(raw) - 1]]
    if raw in found:
        return raw, found[raw]
    raise ValueError(f"Unknown detector '{raw}'")


def choose_classifier(choice=None):
    """choice = classifier id, path to a .pth file, or None (ask the user). Returns (id, Path)."""
    found = discover_classifiers()
    if choice:
        if choice in found:
            return choice, found[choice]
        p = Path(choice)
        if p.is_file():
            return p.stem, p
        raise FileNotFoundError(
            f"Classifier '{choice}' not found. Available: {list(found) or 'none (put .pth files in models/classifiers/)'}"
        )
    if not found:
        raise FileNotFoundError(
            f"No classifier weights found in {CLASSIFIER_DIR}. Put your .pth files there."
        )
    ids = list(found)
    default = DEFAULT_CLASSIFIER if DEFAULT_CLASSIFIER in found else ids[0]
    print("\nAvailable classifiers:")
    for n, i in enumerate(ids, 1):
        print(f"  [{n}] {i}{'   (default)' if i == default else ''}")
    raw = input(f"Choose classifier (number or name, Enter = {default}): ").strip()
    if not raw:
        return default, found[default]
    if raw.isdigit() and 1 <= int(raw) <= len(ids):
        return ids[int(raw) - 1], found[ids[int(raw) - 1]]
    if raw in found:
        return raw, found[raw]
    raise ValueError(f"Unknown classifier '{raw}'")


def detector_imgsz(det_model, override=None):
    if override:
        return int(override)
    try:
        v = det_model.overrides.get("imgsz", DEFAULT_IMGSZ)
        if isinstance(v, (list, tuple)):
            v = max(v)
        v = int(v)
        return v if v > 0 else DEFAULT_IMGSZ
    except Exception:
        return DEFAULT_IMGSZ


def ask_video(arg=None):
    if arg:
        return arg
    raw = input(f"Video path (Enter = {DEFAULT_VIDEO}): ").strip().strip('"')
    return raw or DEFAULT_VIDEO


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(VALID_EXTS))


def pick_file(title):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            return filedialog.askopenfilename(
                title=title, filetypes=[("Image Files", " ".join("*" + e for e in VALID_EXTS))]
            )
        finally:
            root.destroy()
    except Exception:
        return input(f"{title} - enter path: ").strip().strip('"')


def pick_dir(title):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            return filedialog.askdirectory(title=title)
        finally:
            root.destroy()
    except Exception:
        return input(f"{title} - enter path: ").strip().strip('"')


def load_for_tests(classifier_choice=None):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        clf_id, clf_path = choose_classifier(classifier_choice)
        model, class_names, transform, arch = load_classifier(str(clf_path), device)
    except Exception as e:
        print(f"[ERROR] {e}")
        return None
    print(f"\n[Loaded Classifier] {clf_id} -> {clf_path} ({arch}) | {len(class_names)} classes")
    print("Class order: " + ", ".join(f"{i}={c}" for i, c in enumerate(class_names)))
    return device, model, class_names, transform


# -----------------------------------------------------------
# 2. MODULE A: IMAGE & FOLDER TEST
# -----------------------------------------------------------
def run_image_test_suite(classifier_choice=None):
    loaded = load_for_tests(classifier_choice)
    if loaded is None:
        return
    device, model, class_names, transform = loaded

    print("-" * 40)
    print(" [1] Test a Single Image File")
    print(" [2] Test an Entire Folder of Images")
    print("-" * 40)
    choice = input("Select test mode (1 or 2): ").strip()

    if choice == "1":
        path = pick_file("Select Test Image")
        if not path:
            print("No image selected.")
            return
        img = Image.open(path).convert("RGB")
        probs = predict_probs(model, [transform(img)], device)[0]
        top_p, top_i = torch.topk(probs, min(3, len(class_names)))
        print("\n" + "=" * 50)
        print(f"TEST RESULT FOR: {os.path.basename(path)}")
        print("=" * 50)
        for rank, (p, i) in enumerate(zip(top_p, top_i), 1):
            print(f"#{rank}: {class_names[i.item()]:<25} | Confidence: {p.item() * 100:>6.2f}%")
        print("=" * 50 + "\n")

    elif choice == "2":
        folder = pick_dir("Select Folder of Test Images")
        if not folder:
            print("No folder selected.")
            return
        files = list_images(folder)
        if not files:
            print(f"No valid images found in {folder}.")
            return

        print(f"\nEvaluating {len(files)} images in '{os.path.basename(folder)}'...\n")
        print(f"{'FILENAME':<25} | {'TOP-1':<18} {'CONF':>7} | {'TOP-2':<18} {'CONF':>7}")
        print("-" * 85)
        for fn in files:
            name = fn if len(fn) <= 23 else fn[:20] + "..."
            try:
                img = Image.open(os.path.join(folder, fn)).convert("RGB")
                probs = predict_probs(model, [transform(img)], device)[0]
                top_p, top_i = torch.topk(probs, min(2, len(class_names)))
                t1 = f"{class_names[top_i[0].item()]:<18} {top_p[0].item() * 100:>6.2f}%"
                t2 = (
                    f"{class_names[top_i[1].item()]:<18} {top_p[1].item() * 100:>6.2f}%"
                    if len(top_i) > 1
                    else ""
                )
                print(f"{name:<25} | {t1} | {t2}")
            except Exception as e:
                print(f"{name:<25} | ERROR: {e}")
        print("-" * 85 + "\nFolder test complete.\n")
    else:
        print("Invalid selection.")


# -----------------------------------------------------------
# 3. MODULE C: LABELED FOLDER EVALUATION
# -----------------------------------------------------------
def run_labeled_eval(classifier_choice=None):
    loaded = load_for_tests(classifier_choice)
    if loaded is None:
        return
    device, model, class_names, transform = loaded

    root = pick_dir("Select folder containing one sub-folder per species")
    if not root:
        print("No folder selected.")
        return

    exact = {c: i for i, c in enumerate(class_names)}
    lower = {c.lower(): i for i, c in enumerate(class_names)}

    samples = []
    for sub in sorted(os.listdir(root)):
        sub_path = os.path.join(root, sub)
        if not os.path.isdir(sub_path):
            continue
        idx = exact.get(sub, lower.get(sub.lower()))
        if idx is None:
            print(f"[skip] folder '{sub}' does not match any trained class")
            continue
        samples += [(os.path.join(sub_path, f), idx) for f in list_images(sub_path)]

    if not samples:
        print("No labeled images found.")
        return

    print(f"\nEvaluating {len(samples)} labeled images...")
    n_cls = len(class_names)
    total = np.zeros(n_cls, dtype=int)
    correct = np.zeros(n_cls, dtype=int)
    confusion = [Counter() for _ in range(n_cls)]

    batch_t, batch_y = [], []

    def flush():
        if not batch_t:
            return
        preds = predict_probs(model, batch_t, device).argmax(1).tolist()
        for y, p in zip(batch_y, preds):
            total[y] += 1
            if p == y:
                correct[y] += 1
            else:
                confusion[y][p] += 1
        batch_t.clear()
        batch_y.clear()

    for path, y in samples:
        try:
            batch_t.append(transform(Image.open(path).convert("RGB")))
            batch_y.append(y)
        except Exception as e:
            print(f"[skip] {path}: {e}")
        if len(batch_t) >= 32:
            flush()
    flush()

    print("\n" + "=" * 78)
    print(f"{'CLASS':<24}{'N':>5}{'ACC':>9}   MOST COMMON MISTAKE")
    print("-" * 78)
    recalls = []
    for i, name in enumerate(class_names):
        if total[i] == 0:
            continue
        acc = correct[i] / total[i]
        recalls.append(acc)
        mistake = ""
        if confusion[i]:
            wc, wn = confusion[i].most_common(1)[0]
            mistake = f"{class_names[wc]} ({wn}/{total[i]})"
        print(f"{name:<24}{total[i]:>5}{acc * 100:>8.1f}%   {mistake}")
    print("-" * 78)
    print(f"Overall accuracy : {correct.sum() / total.sum() * 100:.2f}%")
    print(f"Balanced accuracy: {np.mean(recalls) * 100:.2f}%")
    print("=" * 78 + "\n")


# -----------------------------------------------------------
# 4. MODULE B: LIVE VIDEO PIPELINE & DENSITY DASHBOARD
# -----------------------------------------------------------
def run_video_pipeline(
    video_path=DEFAULT_VIDEO,
    detector_id=DEFAULT_DETECTOR,
    detector_path=None,
    classifier_id=DEFAULT_CLASSIFIER,
    classifier_weights=None,
    imgsz=None,
    tracker_yaml=None,
    output_csv=None,
    output_video_path=None,
    loop_video=False,
):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    print("\n" + "=" * 60)
    print(" >>> LAUNCHING LIVE GEO-FISH PIPELINE & DENSITY DASHBOARD <<<")
    print("=" * 60 + "\n")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if detector_path is None:
        detector_id, detector_path = choose_detector(detector_id)
    if not Path(detector_path).is_file():
        raise FileNotFoundError(f"Detector weights not found: {detector_path}")

    if classifier_weights is None:
        classifier_id, classifier_weights = choose_classifier(classifier_id)
    classifier_weights = str(classifier_weights)

    tracker_yaml = tracker_yaml or find_tracker()
    output_csv = output_csv or f"fish_taxonomic_log_{detector_id}_{classifier_id}.csv"
    output_video_path = output_video_path or f"recorded_pipeline_output_{detector_id}_{classifier_id}.mp4"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Loading detector: {detector_id} ({detector_path})")
    det_model = load_detector(detector_path)
    imgsz = detector_imgsz(det_model, imgsz)
    print(f"Detector inference size: {imgsz}px")

    model, class_names, crop_transform, arch = load_classifier(classifier_weights, device)
    print(f"Loaded classifier: {classifier_id} ({arch}), {len(class_names)} classes")

    blocked = {i for i, n in enumerate(class_names) if any(b in n.lower() for b in BLOCKED_KEYWORDS)}
    non_species = {i for i, n in enumerate(class_names) if n.lower() in NON_SPECIES}
    display_species = [n for i, n in enumerate(class_names) if i not in blocked and i not in non_species]

    palette = [
        (0, 255, 0), (255, 128, 0), (255, 0, 128), (0, 255, 255),
        (128, 255, 0), (0, 128, 255), (180, 105, 255), (255, 215, 0),
        (255, 105, 180), (50, 205, 50), (138, 43, 225), (255, 69, 0),
    ]
    species_colors = {n: palette[i % len(palette)] for i, n in enumerate(display_species)}

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_box_area = fw * fh * 0.15
    min_box_area = 1500

    heatmap = np.zeros((fh, fw), dtype=np.float32)
    fig, ax = plt.subplots(figsize=(8, 3), dpi=100)
    canvas = FigureCanvasAgg(fig)

    frame_data, frames_list, counts_list = [], [], []
    active_fish, track_history = {}, {}
    timeout_frames = 12

    frame_idx = 0
    playback_delay = 30
    last_plot_img = None
    writer = None
    is_recording = True
    show_heatmap = False

    window = f"GeoFish: Integrated Pipeline Dashboard [{detector_id} + {classifier_id}]"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, 1600, 720)

    print("\nControls: [H] heatmap | [F] faster | [S] slower | [Q] quit\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if writer is not None:
                    writer.release()
                    writer = None
                is_recording = False
                if not loop_video:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                active_fish.clear()
                track_history.clear()
                heatmap.fill(0)
                det_model.predictor = None
                continue

            res = det_model.track(
                frame, conf=0.18, iou=0.50, imgsz=imgsz, max_det=1500,
                persist=True, tracker=tracker_yaml, verbose=False,
            )[0]

            species_counts = {sp: 0 for sp in display_species}
            unsure_count = 0

            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy()
                ids = (
                    res.boxes.id.cpu().numpy().astype(int)
                    if res.boxes.id is not None
                    else np.zeros(len(boxes), dtype=int)
                )
            else:
                boxes, ids = [], []

            dets, tensors = [], []
            for box, tid in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)
                w, h = x2 - x1, y2 - y1
                if w * h < min_box_area or w * h > max_box_area:
                    continue
                px, py = int(w * 0.15), int(h * 0.15)
                crop = frame[max(0, y1 - py):min(fh, y2 + py), max(0, x1 - px):min(fw, x2 + px)]
                if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
                    continue

                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(heatmap, (cx, cy), max(12, int(min(w, h) * 0.6)), 1.0, -1)

                tensors.append(crop_transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
                dets.append((x1, y1, x2, y2, int(tid)))

            if tensors:
                probs = predict_probs(model, tensors, device)
                k = min(2, probs.shape[1])
                top_p, top_i = torch.topk(probs, k, dim=1)

                for j, (x1, y1, x2, y2, tid) in enumerate(dets):
                    p1 = top_p[j][0].item()
                    p2 = top_p[j][1].item() if k > 1 else 0.0
                    pred_idx = top_i[j][0].item()

                    if (
                        pred_idx in blocked
                        or pred_idx in non_species
                        or p1 < MIN_CONF
                        or (p1 - p2) < MIN_MARGIN
                    ):
                        instant = "Unrecognised"
                    else:
                        instant = class_names[pred_idx]

                    if tid != 0:
                        active_fish[tid] = frame_idx
                        hist = track_history.setdefault(tid, deque(maxlen=10))
                        hist.append(instant)
                        smoothed = Counter(hist).most_common(1)[0][0]
                    else:
                        smoothed = instant

                    if smoothed in species_counts:
                        color = species_colors[smoothed]
                        label = f"{smoothed} {p1 * 100:.0f}% [ID:{tid}]"
                        species_counts[smoothed] += 1
                    else:
                        color = (0, 165, 255)
                        label = f"Unsure [ID:{tid}]"
                        unsure_count += 1

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(y1 - 8, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

            heatmap *= 0.985
            render = frame.copy()
            if show_heatmap:
                norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                render = cv2.addWeighted(render, 0.65, cv2.applyColorMap(norm, cv2.COLORMAP_JET), 0.35, 0)
                cv2.putText(render, "[DENSITY HEATMAP ACTIVE - Press 'H']", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            active_fish = {k: v for k, v in active_fish.items() if frame_idx - v < timeout_frames}
            track_history = {k: v for k, v in track_history.items() if k in active_fish}
            total_tracked = len(active_fish)

            # ---- sidebar ----
            sw = 600
            side = np.full((fh, sw, 3), 35, dtype=np.uint8)
            cv2.putText(side, "REGIONAL SPECIES DASHBOARD", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(side, f"Active Fish Count: {total_tracked}", (25, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(
                side,
                f"Det: {detector_id} | Clf: {classifier_id} | Heatmap: {'ON' if show_heatmap else 'OFF'} (H)",
                (25, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 200, 200),
                1,
            )
            cv2.line(side, (20, 115), (sw - 20, 115), (100, 100, 100), 2)

            y = 145
            for sp in display_species:
                cnt = species_counts[sp]
                col = species_colors[sp]
                cv2.putText(side, sp, (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)
                cv2.putText(side, f"Count: {cnt}", (360, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
                cv2.putText(side, "[Active]" if cnt else "[None]", (480, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (0, 255, 0) if cnt else (120, 120, 120), 1)
                y += 30
            cv2.putText(side, "Unrecognised", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 165, 255), 2)
            cv2.putText(side, f"Count: {unsure_count}", (360, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 165, 255), 1)
            cv2.putText(side, "[Unsure]", (480, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 1)

            combined = cv2.hconcat([side, render])

            frames_list.append(frame_idx)
            counts_list.append(total_tracked)
            frame_data.append({
                "frame": frame_idx,
                "total_count": total_tracked,
                "unrecognised": unsure_count,
                **species_counts,
            })

            if frame_idx % 10 == 0 or last_plot_img is None:
                ax.clear()
                ax.plot(frames_list[-200:], counts_list[-200:], color="#00a896", linewidth=2)
                ax.set_title(f"Live Population Curve | Frame Delay: {playback_delay}ms", fontsize=10, fontweight="bold")
                ax.set_xlabel("Frames")
                ax.set_ylabel("Active Fish")
                ax.grid(True, linestyle="--", alpha=0.5)
                fig.tight_layout()
                canvas.draw()
                plot_bgr = cv2.cvtColor(np.asarray(canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)
                cw = combined.shape[1]
                last_plot_img = cv2.resize(plot_bgr, (cw, int(plot_bgr.shape[0] * cw / plot_bgr.shape[1])))

            dashboard = cv2.vconcat([combined, last_plot_img])

            if output_video_path and writer is None and is_recording:
                dh, dw = dashboard.shape[:2]
                writer = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (dw, dh))
            if writer is not None and is_recording:
                writer.write(dashboard)

            cv2.imshow(window, dashboard)
            frame_idx += 1

            key = cv2.waitKey(playback_delay) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("h"):
                show_heatmap = not show_heatmap
            elif key == ord("f"):
                playback_delay = max(1, playback_delay - 10)
            elif key == ord("s"):
                playback_delay += 10
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        plt.close(fig)
        if frame_data:
            pd.DataFrame(frame_data).fillna(0).to_csv(output_csv, index=False)
            print(f"\nPipeline session ended. Log saved to: {output_csv}")


# -----------------------------------------------------------
# 4b. MODULE D: COMPARE DETECTORS ON THE SAME VIDEO (headless)
# -----------------------------------------------------------
def run_compare(
    video_path,
    detectors,
    classifier_id=None,
    classifier_weights=None,
    tracker_yaml=None,
    max_frames=600,
    imgsz_override=None,
    out_csv="model_comparison.csv",
):
    import gc

    import cv2
    import pandas as pd

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not detectors:
        raise FileNotFoundError(f"No detectors to compare (put .pt/.pth files in {DETECTOR_DIR})")

    if classifier_weights is None:
        classifier_id, classifier_weights = choose_classifier(classifier_id)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, class_names, crop_transform, arch = load_classifier(str(classifier_weights), device)
    non_species = {i for i, n in enumerate(class_names) if n.lower() in NON_SPECIES}
    tracker_yaml = tracker_yaml or find_tracker()

    print("\n" + "=" * 60)
    print(
        f" COMPARING {len(detectors)} DETECTORS with classifier [{classifier_id}] "
        f"on {os.path.basename(video_path)} (first {max_frames} frames each)"
    )
    print("=" * 60)

    rows = []
    for mid, dpath in detectors.items():
        print(f"\n[{mid}] loading {Path(dpath).name} ...")
        det = load_detector(dpath)
        imgsz = detector_imgsz(det, imgsz_override)

        cap = cv2.VideoCapture(video_path)
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        min_area, max_area = 1500, fw * fh * 0.15

        active, ids_seen = {}, set()
        n_frames = n_boxes = n_unsure = active_sum = 0
        conf_sum = 0.0
        t0 = time.time()

        while n_frames < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            res = det.track(
                frame, conf=0.18, iou=0.50, imgsz=imgsz, max_det=1500,
                persist=True, tracker=tracker_yaml, verbose=False,
            )[0]

            tensors = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                tids = (
                    res.boxes.id.cpu().numpy().astype(int)
                    if res.boxes.id is not None
                    else np.zeros(len(xyxy), dtype=int)
                )
                for box, c, tid in zip(xyxy, confs, tids):
                    x1, y1, x2, y2 = map(int, box)
                    w, h = x2 - x1, y2 - y1
                    if w * h < min_area or w * h > max_area:
                        continue
                    px, py = int(w * 0.15), int(h * 0.15)
                    crop = frame[max(0, y1 - py):min(fh, y2 + py), max(0, x1 - px):min(fw, x2 + px)]
                    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
                        continue
                    tensors.append(crop_transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
                    n_boxes += 1
                    conf_sum += float(c)
                    if tid != 0:
                        active[int(tid)] = n_frames
                        ids_seen.add(int(tid))

            if tensors:
                probs = predict_probs(model, tensors, device)
                k = min(2, probs.shape[1])
                top_p, top_i = torch.topk(probs, k, dim=1)
                for j in range(len(tensors)):
                    p1 = top_p[j][0].item()
                    p2 = top_p[j][1].item() if k > 1 else 0.0
                    if top_i[j][0].item() in non_species or p1 < MIN_CONF or (p1 - p2) < MIN_MARGIN:
                        n_unsure += 1

            active = {t: f for t, f in active.items() if n_frames - f < 12}
            active_sum += len(active)
            n_frames += 1
            if n_frames % 25 == 0:
                print(f"   {n_frames} frames...", end="\r")
        cap.release()

        secs = max(time.time() - t0, 1e-9)
        avg_active = active_sum / max(n_frames, 1)
        rows.append({
            "detector": mid,
            "classifier": classifier_id,
            "imgsz": imgsz,
            "frames": n_frames,
            "proc_fps": round(n_frames / secs, 1),
            "boxes_per_frame": round(n_boxes / max(n_frames, 1), 2),
            "avg_box_conf": round(conf_sum / max(n_boxes, 1), 3),
            "avg_active_fish": round(avg_active, 2),
            "unique_track_ids": len(ids_seen),
            "ids_per_active_fish": round(len(ids_seen) / max(avg_active, 1e-9), 2) if avg_active else 0.0,
            "unsure_pct": round(100 * n_unsure / max(n_boxes, 1), 1),
        })
        print(f"   done: {n_frames} frames in {secs:.1f}s ({n_frames / secs:.1f} fps)")
        del det
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("\n" + "=" * 78)
    print(df.to_string(index=False))
    print("=" * 78)
    print(f"Saved: {out_csv}\n")


# -----------------------------------------------------------
# 5. MAIN MENU
# -----------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="GeoFish offline suite")
    ap.add_argument("--mode", choices=["1", "2", "3", "4"],
                    help="1 images, 2 video dashboard, 3 labeled eval, 4 compare detectors")
    ap.add_argument("--model", help="detector id from models/detectors/ (e.g. yolo11m, dinov2_s), "
                                    "a path to a .pt/.pth file, or (mode 4) a comma-separated list of ids")
    ap.add_argument("--classifier", help="classifier id from models/classifiers/ "
                                         "(e.g. convnext_s, efficientnetv2_s, mobilenetv3, resnet50) "
                                         "or path to a .pth file")
    ap.add_argument("--video", help=f"video file (default {DEFAULT_VIDEO})")
    ap.add_argument("--imgsz", type=int, help="detector inference size (default: the size it was trained at)")
    ap.add_argument("--loop", action="store_true", help="loop the video (mode 2)")
    ap.add_argument("--max-frames", type=int, default=600, help="frames per detector in mode 4")
    args = ap.parse_args()

    choice = args.mode
    if choice is None:
        print("\n" + "=" * 50)
        print(" GEO-FISH UNIFIED EXECUTABLE SUITE")
        print("=" * 50)
        print(" [1] Run Image / Folder Test Suite")
        print(" [2] Run Live Video Pipeline & Heatmap Dashboard")
        print(" [3] Evaluate a Labeled Folder (accuracy report)")
        print(" [4] Compare all detectors on one video")
        print("=" * 50)
        choice = input("Enter your choice (1, 2, 3 or 4): ").strip()

    if choice == "1":
        run_image_test_suite(args.classifier)
    elif choice == "2":
        detector_id, detector_path = choose_detector(args.model)
        classifier_id, classifier_path = choose_classifier(args.classifier)
        run_video_pipeline(
            video_path=ask_video(args.video),
            detector_id=detector_id,
            detector_path=detector_path,
            classifier_id=classifier_id,
            classifier_weights=classifier_path,
            imgsz=args.imgsz,
            loop_video=args.loop,
        )
    elif choice == "3":
        run_labeled_eval(args.classifier)
    elif choice == "4":
        found = discover_detectors()
        if args.model:
            wanted = {}
            for name in args.model.split(","):
                i, p = choose_detector(name.strip())
                wanted[i] = p
        else:
            wanted = found
        classifier_id, classifier_path = choose_classifier(args.classifier)
        run_compare(
            ask_video(args.video),
            wanted,
            classifier_id=classifier_id,
            classifier_weights=classifier_path,
            max_frames=args.max_frames,
            imgsz_override=args.imgsz,
        )
    else:
        print("Invalid choice. Exiting.")


if __name__ == "__main__":
    main()