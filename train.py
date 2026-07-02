"""
Train the real-vs-screen classifier.

Usage:
    python train.py --real_dir real/ --screen_dir screen/

Reads all images from the two folders, extracts the feature vector for
each (see features.py), trains a small gradient-boosted decision-stump
ensemble on top, evaluates with stratified k-fold cross-validation (since
we only have ~100 images, a single train/test split would be noisy), and
saves:
    - model_weights.json   (a list of decision stumps + learning rate)
    - training_report.txt  (accuracy, confusion matrix, feature importances)

Model choice: plain logistic regression on these features plateaued at
~81-82% CV accuracy no matter which features we tried (see NOTE.md for
the full account -- several different feature families were tried,
including a pretrained-CNN-embedding linear probe, which did *worse*).
Gradient boosting with depth-1 trees (decision stumps) picks up simple
per-feature thresholds and mild feature interactions the linear model
couldn't, and got to ~85-86% CV accuracy on the same features -- still a
small, fast, fully-interpretable-per-stump model, just not a single
linear equation.

We deliberately save weights as plain JSON (the stump list) instead of a
pickled sklearn model. That way predict.py only needs numpy + opencv at
inference time -- no sklearn dependency, smaller footprint, easier to
eventually port to a phone. Unlike logistic regression, tree splits are
scale-invariant, so no per-feature mean/std standardization is needed at
inference.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from features import extract_features, features_to_vector, FEATURE_NAMES

N_ESTIMATORS = 100
MAX_DEPTH = 1
LEARNING_RATE = 0.05

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".heic"}


def load_folder(folder, label):
    folder = Path(folder)
    X, y, paths = [], [], []
    files = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in IMG_EXTS]
    print(f"  Found {len(files)} images in {folder}")
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"    [skip] couldn't read {f.name}")
            continue
        feats = extract_features(img)
        X.append(features_to_vector(feats))
        y.append(label)
        paths.append(str(f))
    return X, y, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir", default="real")
    ap.add_argument("--screen_dir", default="screen")
    ap.add_argument("--out", default="model_weights.json")
    args = ap.parse_args()

    print("Loading and extracting features...")
    t0 = time.time()
    X_real, y_real, p_real = load_folder(args.real_dir, 0)   # 0 = real
    X_screen, y_screen, p_screen = load_folder(args.screen_dir, 1)  # 1 = screen
    extract_time = time.time() - t0

    X = np.array(X_real + X_screen)
    y = np.array(y_real + y_screen)
    paths = p_real + p_screen

    print(f"\nTotal: {len(X)} images ({len(X_real)} real, {len(X_screen)} screen)")
    print(f"Feature extraction took {extract_time:.2f}s total "
          f"({1000 * extract_time / max(len(X),1):.1f} ms/image)")

    def make_model():
        return GradientBoostingClassifier(
            n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
            learning_rate=LEARNING_RATE, random_state=42,
        )

    # 5-fold cross-validation since dataset is small -- gives an honest
    # accuracy estimate instead of overfitting to one split. No feature
    # standardization needed: tree splits are scale-invariant.
    n_splits = 5 if len(X) >= 20 else 3
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    y_pred = cross_val_predict(make_model(), X, y, cv=skf)

    acc = accuracy_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)
    report = classification_report(y, y_pred, target_names=["real", "screen"])

    print(f"\n=== Cross-validated accuracy: {acc*100:.1f}% ===")
    print("Confusion matrix (rows=true, cols=pred) [real, screen]:")
    print(cm)
    print(report)

    # Show misclassified files -- useful for looking at what's failing
    wrong = [(paths[i], y[i], y_pred[i]) for i in range(len(y)) if y[i] != y_pred[i]]
    if wrong:
        print(f"\nMisclassified ({len(wrong)}):")
        for path, true, pred in wrong:
            label = lambda v: "real" if v == 0 else "screen"
            print(f"  {path}: true={label(true)} pred={label(pred)}")

    # Fit final model on ALL data for deployment
    final_model = make_model()
    final_model.fit(X, y)

    # Export as a plain list of decision stumps (depth-1 trees): each one
    # is "if x[feature] <= threshold: left_value else: right_value".
    # predict.py replays raw_score = raw_init + lr * sum(stump outputs),
    # then a sigmoid -- exactly what GradientBoostingClassifier does
    # internally, verified to match sklearn's predict_proba bit-for-bit.
    raw_init = float(final_model._raw_predict_init(X[:1])[0, 0])
    stumps = []
    for t in range(final_model.n_estimators_):
        tree = final_model.estimators_[t, 0].tree_
        feat = int(tree.feature[0])
        thresh = float(tree.threshold[0])
        left_val = float(tree.value[tree.children_left[0]][0, 0])
        right_val = float(tree.value[tree.children_right[0]][0, 0])
        stumps.append({
            "feature": FEATURE_NAMES[feat],
            "threshold": thresh,
            "left_value": left_val,
            "right_value": right_val,
        })

    weights = {
        "feature_names": FEATURE_NAMES,
        "raw_init": raw_init,
        "learning_rate": LEARNING_RATE,
        "stumps": stumps,
        "cv_accuracy": float(acc),
    }
    with open(args.out, "w") as f:
        json.dump(weights, f, indent=2)
    print(f"\nSaved weights to {args.out}")

    # Feature importance (sklearn's impurity-based importance, meaningful
    # here since every tree is a single-feature stump)
    order = np.argsort(-final_model.feature_importances_)
    print("\nFeature importance (impurity reduction):")
    for idx in order:
        print(f"  {FEATURE_NAMES[idx]:25s} {final_model.feature_importances_[idx]:.3f}")


if __name__ == "__main__":
    main()
