# ── utils/predictor.py ───────────────────────────────────────────────────────
"""
Waste image predictor.

Toggle USE_MOCK = False and set MODEL_PATH once resnet50_waste.h5 is available.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
USE_MOCK: bool = False
MODEL_PATH: Path = Path("model/output/resnet50_waste.h5")

# ── Class metadata ────────────────────────────────────────────────────────────
CLASSES: dict[str, dict[str, Any]] = {
    "cardboard": {
        "label": "Cardboard",
        "recyclable": True,
        "icon": "♻️",
        "color": "#a0c4ff",
        "recycle_bin": "Blue / Paper & Card Bin",
        "description": "Cardboard is a highly recyclable material made from paper pulp.",
        "tips": [
            "Flatten boxes before recycling.",
            "Remove any tape or staples if possible.",
            "Keep dry — wet cardboard is harder to recycle.",
        ],
    },
    "glass": {
        "label": "Glass",
        "recyclable": True,
        "icon": "🍶",
        "color": "#caffbf",
        "recycle_bin": "Green / Glass Bin",
        "description": "Glass can be recycled indefinitely without loss of quality.",
        "tips": [
            "Rinse bottles and jars before recycling.",
            "Remove lids (recycle separately if metal).",
            "Do not mix with ceramics or Pyrex.",
        ],
    },
    "metal": {
        "label": "Metal",
        "recyclable": True,
        "icon": "🥫",
        "color": "#ffd6a5",
        "recycle_bin": "Yellow / Mixed Recycling",
        "description": "Metals like aluminium and steel are infinitely recyclable.",
        "tips": [
            "Rinse cans to remove food residue.",
            "Crush cans to save space.",
            "Aluminium foil can also be recycled when clean.",
        ],
    },
    "paper": {
        "label": "Paper",
        "recyclable": True,
        "icon": "📄",
        "color": "#fdffb6",
        "recycle_bin": "Blue / Paper & Card Bin",
        "description": "Paper is one of the most commonly recycled materials.",
        "tips": [
            "Keep paper dry and clean.",
            "Shredded paper can be composted.",
            "Remove plastic windows from envelopes.",
        ],
    },
    "plastic": {
        "label": "Plastic",
        "recyclable": True,
        "icon": "🧴",
        "color": "#c8a0d0",
        "recycle_bin": "Yellow / Mixed Recycling",
        "description": "Many plastics are recyclable — check the resin code on the item.",
        "tips": [
            "Rinse containers before recycling.",
            "Check local guidelines for accepted plastic types.",
            "Avoid single-use plastics where possible.",
        ],
    },
    "trash": {
        "label": "Trash",
        "recyclable": False,
        "icon": "🗑️",
        "color": "#ffadad",
        "recycle_bin": "Black / General Waste",
        "description": "This item does not appear to be recyclable through standard streams.",
        "tips": [
            "Consider whether the item can be reused.",
            "Check for specialist recycling schemes (e-waste, batteries).",
            "Reduce waste at source where possible.",
        ],
    },
}

CLASS_NAMES: list[str] = list(CLASSES.keys())  # fixed order for model output


# ── Predictor ─────────────────────────────────────────────────────────────────
class WastePredictor:
    def __init__(self) -> None:
        self._model = None
        if not USE_MOCK:
            self._load_real_model()

    def _load_real_model(self) -> None:
        import tensorflow as tf  # type: ignore

        self._model = tf.keras.models.load_model(str(MODEL_PATH))

    def predict(self, image_path: str) -> dict[str, Any]:
        if USE_MOCK:
            probs = self._mock_probs()
        else:
            probs = self._real_probs(image_path)

        idx = int(np.argmax(probs))
        class_key = CLASS_NAMES[idx]
        meta = CLASSES[class_key]

        return {
            "class": class_key,
            "label": meta["label"],
            "confidence": round(float(probs[idx]), 4),
            "recyclable": meta["recyclable"],
            "icon": meta["icon"],
            "color": meta["color"],
            "description": meta["description"],
            "tips": meta["tips"],
            "recycle_bin": meta["recycle_bin"],
            "all_probs": {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)},
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _mock_probs() -> np.ndarray:
        """Return random softmax-like probabilities weighted toward one class."""
        weights = np.array([random.random() ** 2 for _ in CLASS_NAMES])
        return weights / weights.sum()

    def _real_probs(self, image_path: str) -> np.ndarray:
        from PIL import Image  # type: ignore

        img = Image.open(image_path).convert("RGB").resize((224, 224))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)  # (1, 224, 224, 3)
        preds = self._model.predict(arr, verbose=0)
        return preds[0]
