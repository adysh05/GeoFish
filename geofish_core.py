"""
geofish_core.py
---------------
Shared classifier loading (MobileNetV3-Large, ResNet-50, EfficientNetV2-S,
ConvNeXt-Small), inference helper, and thresholds for run_geofish.py and server.py.
"""
import os

import torch
import torch.nn as nn
from torchvision import models, transforms

# --- thresholds (tune on real footage) ---
MIN_CONF = 0.40
MIN_MARGIN = 0.10
BLOCKED_KEYWORDS = []
NON_SPECIES = {"empty", "unrecognised", "unrecognized"}


def build_classifier_model(arch, num_classes, dropout=0.4):
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "convnext_small":
        model = models.convnext_small(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Unsupported classifier architecture: '{arch}'")
    return model


def load_classifier(weights_path, device):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Classifier weights not found: {weights_path}")

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)

    class_names = list(ckpt["classes"])  # DO NOT sort / strip / modify
    num_classes = int(ckpt.get("num_classes", len(class_names)))
    if num_classes != len(class_names):
        raise ValueError(f"Checkpoint has {len(class_names)} class names but num_classes={num_classes}")

    arch = ckpt.get("arch", "mobilenet_v3_large")
    img_size = int(ckpt.get("img_size", 224))
    dropout = float(ckpt.get("dropout", 0.4))
    mean = ckpt.get("mean", [0.485, 0.456, 0.406])
    std = ckpt.get("std", [0.229, 0.224, 0.225])

    model = build_classifier_model(arch, num_classes, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return model, class_names, transform, arch


@torch.no_grad()
def predict_probs(model, tensors, device):
    batch = torch.stack(tensors).to(device)
    return torch.softmax(model(batch), dim=1).cpu()