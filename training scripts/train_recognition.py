import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
DROPOUT = 0.4
ARCH = "mobilenet_v3_large"


# ---------------------------------------------------------------
# Data & Hashing Helpers
# ---------------------------------------------------------------
def pil_loader(path):
    with open(path, "rb") as f:
        return Image.open(f).convert("RGB")


def get_file_hash(path):
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomRotation(degrees=45)], p=0.7),
        # REDUCED hue from 0.15 to 0.05 to preserve subtle fish species coloration
        transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05)], p=0.8),
        # REDUCED Gaussian blur probability from 0.3 to 0.1 to avoid losing fine fin/scale details
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5.0))], p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        # REDUCED erasing scale and probability so small fish bounding boxes aren't entirely wiped out
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0)
    ])
    
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, val_tf


def group_dataset_by_hash(dataset, dataset_path):
    # Hash caching added to prevent rehashing tens of thousands of files on every run
    cache_file = Path(dataset_path) / "hash_cache.json"
    hash_cache = {}
    
    if cache_file.exists():
        print(f"[Data] Loading image hash cache from {cache_file}...")
        with open(cache_file, "r") as f:
            hash_cache = json.load(f)

    groups = defaultdict(list)
    print("\n[Data] Computing/loading file hashes to filter duplicate leakage...")
    
    new_hashes_found = False
    for idx, (path, target) in enumerate(dataset.samples):
        path_str = str(path)
        if path_str in hash_cache:
            file_hash = hash_cache[path_str]
        else:
            file_hash = get_file_hash(path)
            hash_cache[path_str] = file_hash
            new_hashes_found = True
            
        groups[(file_hash, target)].append(idx)
        
    if new_hashes_found:
        print(f"[Data] Saving updated hash cache to {cache_file}...")
        with open(cache_file, "w") as f:
            json.dump(hash_cache, f)

    print(f"[Data] Found {len(dataset.samples)} total files -> {len(groups)} unique image groups.")
    return groups


def stratified_split_by_hash(dataset, val_frac, seed, dataset_path):
    rng = random.Random(seed)
    groups = group_dataset_by_hash(dataset, dataset_path)

    class_to_groups = defaultdict(list)
    for (file_hash, target), idxs in groups.items():
        class_to_groups[target].append(idxs)

    train_idx, val_idx = [], []
    for c, group_list in sorted(class_to_groups.items()):
        rng.shuffle(group_list)
        if len(group_list) < 2:
            for idxs in group_list:
                train_idx += idxs
            continue

        n_val_groups = max(1, int(round(len(group_list) * val_frac)))
        n_val_groups = min(n_val_groups, len(group_list) - 1)

        for idxs in group_list[:n_val_groups]:
            val_idx += idxs
        for idxs in group_list[n_val_groups:]:
            train_idx += idxs

    return train_idx, val_idx


def balanced_class_weights(train_targets, num_classes, max_weight=10.0):
    counts = np.bincount(train_targets, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    
    # Use square root smoothing to dampen extreme differences in dataset size
    weights = np.sqrt(len(train_targets) / (num_classes * counts))
    
    # Cap the maximum weight to prevent the model from hyper-fixating on rare classes
    weights = np.clip(weights, 1.0, max_weight)
    
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------
# Model
# ---------------------------------------------------------------
def build_model(num_classes):
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Sequential(
        nn.Dropout(p=DROPOUT),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_backbone_trainable(model, trainable):
    for p in model.features.parameters():
        p.requires_grad = trainable
    for p in model.classifier.parameters():
        p.requires_grad = True


# ---------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------
def run_epoch(model, loader, criterion, device, optimizer=None, freeze_bn=False):
    training = optimizer is not None
    model.train(training)
    if training and freeze_bn:
        model.features.eval()

    total_loss, n = 0.0, 0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            n += images.size(0)
            all_preds.append(outputs.argmax(1).cpu())
            all_labels.append(labels.cpu())

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    return total_loss / max(n, 1), preds, labels


def metrics(preds, labels, num_classes):
    acc = float((preds == labels).mean()) * 100
    recalls = []
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            recalls.append((preds[mask] == c).mean())
    bal = float(np.mean(recalls)) * 100 if recalls else 0.0
    return acc, bal


def print_report(preds, labels, class_names):
    print("\n" + "=" * 78)
    print(f"{'CLASS':<24}{'N':>5}{'ACC':>9}   MOST COMMON MISTAKE")
    print("-" * 78)
    for c, name in enumerate(class_names):
        mask = labels == c
        n = int(mask.sum())
        if n == 0:
            print(f"{name:<24}{0:>5}{'-':>9}")
            continue
        acc = (preds[mask] == c).mean() * 100
        wrong = Counter(preds[mask][preds[mask] != c].tolist())
        mistake = ""
        if wrong:
            wc, wn = wrong.most_common(1)[0]
            mistake = f"{class_names[wc]} ({wn}/{n})"
        print(f"{name:<24}{n:>5}{acc:>8.1f}%   {mistake}")
    print("=" * 78)


def train(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Safely resolve absolute path to dataset
    dataset_path = Path(args.data).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset directory '{dataset_path}' not found!")

    train_tf, val_tf = build_transforms()
    train_ds_full = datasets.ImageFolder(str(dataset_path), transform=train_tf, loader=pil_loader)
    val_ds_full = datasets.ImageFolder(str(dataset_path), transform=val_tf, loader=pil_loader)

    class_names = list(train_ds_full.classes)
    num_classes = len(class_names)
    targets = list(train_ds_full.targets)

    print(f"\n[Dataset] {len(targets)} total entries, {num_classes} classes")
    counts = Counter(targets)
    for idx, name in enumerate(class_names):
        print(f"  [{idx:02d}] {name:<24} {counts[idx]:>5} raw entries")

    train_idx, val_idx = stratified_split_by_hash(train_ds_full, args.val_frac, args.seed, dataset_path)
    train_targets = [targets[i] for i in train_idx]
    has_val = len(val_idx) > 0
    print(f"\nTrain samples: {len(train_idx)} | Val samples: {len(val_idx)}")
    if not has_val:
        print("[WARN] No validation images available - saving final epoch instead of best.")

    pin = device.type == "cuda"
    train_loader = DataLoader(Subset(train_ds_full, train_idx), batch_size=args.batch,
                              shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = (DataLoader(Subset(val_ds_full, val_idx), batch_size=args.batch,
                             shuffle=False, num_workers=args.workers, pin_memory=pin)
                  if has_val else None)

    class_weights = balanced_class_weights(train_targets, num_classes).to(device)
    train_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    eval_criterion = nn.CrossEntropyLoss()

    model = build_model(num_classes).to(device)

    best = {"score": -1.0}

    # Resolve output path relative to script directory, not dataset directory
    out_path = Path(args.out).resolve()

    def save_checkpoint(path, epoch_tag, val_acc, val_bal):
        torch.as_tensor(0)
        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": class_names,
            "class_to_idx": {c: i for i, c in enumerate(class_names)},
            "num_classes": num_classes,
            "arch": ARCH,
            "img_size": IMG_SIZE,
            "dropout": DROPOUT,
            "mean": MEAN,
            "std": STD,
            "epoch": epoch_tag,
            "val_acc": val_acc,
            "val_balanced_acc": val_bal,
        }, str(path))

    def do_epoch(tag, optimizer, freeze_bn):
        tr_loss, tr_p, tr_l = run_epoch(model, train_loader, train_criterion, device,
                                        optimizer=optimizer, freeze_bn=freeze_bn)
        tr_acc, _ = metrics(tr_p, tr_l, num_classes)
        line = f"{tag} - train loss {tr_loss:.4f} acc {tr_acc:5.1f}%"
        if has_val:
            v_loss, v_p, v_l = run_epoch(model, val_loader, eval_criterion, device)
            v_acc, v_bal = metrics(v_p, v_l, num_classes)
            line += f" | val loss {v_loss:.4f} acc {v_acc:5.1f}% bal-acc {v_bal:5.1f}%"
            if v_bal > best["score"]:
                best.update(score=v_bal, epoch=tag)
                save_checkpoint(out_path, tag, v_acc, v_bal)
                line += "  <- best"
        print(line)

    print("\n--- PHASE 1: training classifier head ---")
    set_backbone_trainable(model, False)
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-3)
    for e in range(args.epochs_head):
        do_epoch(f"[P1 {e + 1:02d}/{args.epochs_head:02d}]", opt, freeze_bn=True)

    print("\n--- PHASE 2: fine-tuning full network ---")
    set_backbone_trainable(model, True)
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 5e-5},
        {"params": model.classifier.parameters(), "lr": 3e-4},
    ], weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs_ft, 1), eta_min=1e-6)
    for e in range(args.epochs_ft):
        do_epoch(f"[P2 {e + 1:02d}/{args.epochs_ft:02d}]", opt, freeze_bn=False)
        sched.step()

    if has_val:
        ckpt = torch.load(out_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"\nBest epoch: {best['epoch']} (val balanced acc {best['score']:.1f}%)")
        _, v_p, v_l = run_epoch(model, val_loader, eval_criterion, device)
        print_report(v_p, v_l, class_names)
    else:
        save_checkpoint(out_path, "final", 0.0, 0.0)

    print(f"\nSaved weights to '{out_path}'.")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fish_regional_dataset")
    ap.add_argument("--out", default="robust_fish_identifier.pth")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-ft", type=int, default=20)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    train(a)