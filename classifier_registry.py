"""
classifier_registry.py
----------------------
Finds every classifier .pth file in models/classifiers/ and loads them on demand
with an LRU cache, mirroring detector_registry.py.
"""
import gc
import threading
from collections import OrderedDict
from pathlib import Path

import torch

from geofish_core import load_classifier

LABELS = {
    "mobilenetv3": "MobileNetV3-Large",
    "resnet50": "ResNet-50",
    "efficientnetv2_s": "EfficientNetV2-S",
    "convnext_s": "ConvNeXt-Small",
}


def make_label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " ").title())


class ClassifierRegistry:
    def __init__(self, folder, device, default=None, max_cached=2):
        self.folder = Path(folder)
        self.device = device
        self.paths = {p.stem: p for p in sorted(self.folder.glob("*.pth"))} if self.folder.is_dir() else {}
        self.default = default if default in self.paths else next(iter(self.paths), None)
        self.max_cached = max(1, int(max_cached))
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

    def get(self, name=None):
        name = self.resolve(name)
        dropped = False
        with self._guard:
            entry = self._cache.get(name)
            if entry is None:
                model, class_names, transform, arch = load_classifier(str(self.paths[name]), self.device)
                entry = {
                    "id": name,
                    "model": model,
                    "classes": class_names,
                    "transform": transform,
                    "arch": arch,
                    "lock": threading.Lock(),
                }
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