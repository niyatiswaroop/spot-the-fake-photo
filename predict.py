"""
Usage:
    python predict.py some_image.jpg
Prints ONE number from 0 to 1:
    0 = real photo,  1 = photo of a screen (recapture / fraud)

Approach: a handful of handcrafted physical-signal features (moire,
blur, color cast, edge/line density, glare shape, subpixel-grid
regularity, sensor-noise-residual periodicity -- see features.py) fed
into a small gradient-boosted decision-stump ensemble (see NOTE.md for
why: plain logistic regression on these features plateaued around 81%
CV accuracy; shallow boosted trees got to ~86%). Weights are stored as
plain JSON (model_weights.json) -- a list of stumps -- so this file only
needs numpy + opencv at inference time, no sklearn dependency.
"""

import sys
import json
from pathlib import Path

import cv2
import numpy as np

from features import extract_features, features_to_vector, FEATURE_NAMES

WEIGHTS_PATH = Path(__file__).with_name("model_weights.json")


def _load_weights():
    with open(WEIGHTS_PATH) as f:
        return json.load(f)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _score(x, weights):
    name_to_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    raw = weights["raw_init"]
    lr = weights["learning_rate"]
    for stump in weights["stumps"]:
        idx = name_to_idx[stump["feature"]]
        contrib = stump["left_value"] if x[idx] <= stump["threshold"] else stump["right_value"]
        raw += lr * contrib
    return _sigmoid(raw)


def predict_array(img) -> float:
    """Same scoring logic as predict(), but takes an already-decoded BGR
    image array instead of a file path. Shared by predict() below and by
    demo_server.py (the live-camera demo posts frames straight from the
    browser, no file on disk)."""
    feats = extract_features(img)
    x = features_to_vector(feats)
    weights = _load_weights()
    return float(_score(x, weights))


def predict(image_path: str) -> float:
    img = cv2.imread(image_path)
    if img is None:
        # Fallback for formats OpenCV can't decode (e.g. some HEIC) via PIL.
        from PIL import Image
        pil_img = Image.open(image_path).convert("RGB")
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    return predict_array(img)


if __name__ == "__main__":
    print(predict(sys.argv[1]))
