"""
Measures predict.py latency two ways:

1. "Cold" (realistic): timing `python predict.py img.jpg` as a fresh
   subprocess -- this is exactly how the grader will invoke it, so it
   includes Python interpreter startup + imports + model load.
2. "Warm" (algorithm-only): timing just extract_features() + inference
   inside one long-running process, model loaded once -- this is what
   the cost-per-image-at-scale math should use, since a real server
   keeps the process warm and loads the model once.

Usage:
    python measure_latency.py real/*.jpg screen/*.jpg
    python measure_latency.py real/ screen/   (directories are expanded)
"""

import glob
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2

from features import extract_features, features_to_vector
import predict as predict_mod

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(args):
    paths = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            paths += [str(f) for f in sorted(p.iterdir()) if f.suffix.lower() in IMG_EXTS]
        else:
            paths += glob.glob(a)
    return paths


def measure_cold(paths, n):
    times = []
    for p in paths[:n]:
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "predict.py", p],
                        capture_output=True, check=True)
        times.append(time.perf_counter() - t0)
    return times


def measure_warm(paths, n):
    weights = predict_mod._load_weights()
    times = []
    for p in paths[:n]:
        t0 = time.perf_counter()
        img = cv2.imread(p)
        feats = extract_features(img)
        x = features_to_vector(feats)
        predict_mod._score(x, weights)
        times.append(time.perf_counter() - t0)
    return times


def summarize(name, times):
    ms = [t * 1000 for t in times]
    ms_sorted = sorted(ms)
    n = len(ms)
    p50 = ms_sorted[n // 2]
    p95 = ms_sorted[min(n - 1, int(n * 0.95))]
    print(f"{name}: n={n}  mean={sum(ms)/n:.1f} ms  p50={p50:.1f} ms  p95={p95:.1f} ms  "
          f"min={min(ms):.1f} ms  max={max(ms):.1f} ms")


def main():
    args = sys.argv[1:] or ["real", "screen"]
    paths = collect_images(args)
    if not paths:
        print("No images found. Pass image paths or folders, e.g.:\n"
              "  python measure_latency.py real screen")
        sys.exit(1)

    n_cold = min(15, len(paths))   # subprocess spawns are slow to run many of
    n_warm = len(paths)

    print(f"Device: {platform.processor() or platform.machine()}, "
          f"{platform.system()} {platform.release()}, Python {platform.python_version()}")
    print(f"Found {len(paths)} images.\n")

    warm_times = measure_warm(paths, n_warm)
    summarize("Warm (algorithm-only, model preloaded)", warm_times)

    cold_times = measure_cold(paths, n_cold)
    summarize("Cold (fresh `python predict.py img.jpg` process, as graded)", cold_times)


if __name__ == "__main__":
    main()
