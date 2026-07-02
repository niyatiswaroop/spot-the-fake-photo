# Spot the Fake Photo

Given one image, decide whether it's a **real photo** or a **photo of a screen**
(someone re-photographing a phone/laptop/printout instead of the real thing).

```
$ python predict.py some_image.jpg
0.13
```

Output is a single number **0-1** (1 = photo-of-a-screen).

## Results

| Metric | Value |
|---|---|
| Cross-validated accuracy | **86.7%** (5-fold stratified, 105 images) |
| Latency (cold, as graded) | **~300 ms/image** on a laptop CPU (Apple M5) |
| Latency (warm, model preloaded) | **~160 ms/image** |
| Cost at scale | **~$0.003 per 1,000 images** on a small cloud CPU instance; effectively free on-device |

See [NOTE.md](NOTE.md) for the full write-up: approach, why these numbers, what
was tried and rejected, and what's diagnosed as the main remaining error mode.

## Approach

A hybrid of **handcrafted physical-capture-signal features + a small gradient-boosted
decision-stump ensemble**, rather than a CNN trained end-to-end — with only ~105
self-collected images, a deep model overfits fast, while classical capture-artifact
features generalize better.

Each image is reduced to 12 numbers describing *how* it was captured (not *what* is
in it):

- **Moiré / frequency-domain energy** — a screen's subpixel grid interferes with the
  camera's sensor grid.
- **Subpixel-grid regularity** (2D autocorrelation) — a screen's grid is a near-perfect
  lattice; natural repeating textures are only quasi-periodic.
- **Sensor-noise-residual periodicity** — a screen recapture gets demosaiced twice
  (once by the display, once by the recapturing camera); isolated via denoising.
- **Global sharpness** (Laplacian variance) — flat screens tend to be optically
  uniform vs. natural depth-of-field.
- **Glare-blob compactness** — flash reflecting off a screen/glossy print forms one
  crisp, near-circular blob; natural bright spots don't. Strongest single feature
  (AUC 0.81 alone).
- **Color stats, edge/line density, texture entropy** — blue-channel bias, hue
  entropy, Hough line counts (bezels/page borders), LBP-style texture entropy.

Four modeling approaches were tried (logistic regression, a refined feature set,
pretrained-CNN transfer learning, and the final gradient-boosted stumps) before
settling on the current one — see [NOTE.md](NOTE.md) for results and reasoning on
each.

Weights are exported as plain JSON (`model_weights.json`, a list of decision stumps),
so `predict.py` only needs `numpy` + `opencv-python` at inference time — no
`scikit-learn` dependency, and no network round-trip.

## Quickstart

```bash
pip install -r requirements.txt
python predict.py path/to/image.jpg
```

## Project structure

```
predict.py          # inference entrypoint: python predict.py image.jpg
features.py         # the 12 handcrafted capture-signal features
train.py             # trains the model from real/ and screen/ folders
model_weights.json   # trained model (decision-stump ensemble), plain JSON
measure_latency.py   # measures cold (subprocess) and warm latency
demo_server.py       # live webcam demo (Flask)
demo.html            # front-end for the live demo
NOTE.md              # full write-up: approach, accuracy, latency, cost, next steps
```

## Training

Requires `scikit-learn` (not needed for `predict.py` itself). Point it at folders of
labeled images:

```bash
python train.py --real_dir real/ --screen_dir screen/
```

This re-extracts features, runs 5-fold stratified cross-validation, and writes a new
`model_weights.json` plus a feature-importance breakdown.

## Latency measurement

```bash
python measure_latency.py real screen
```

Reports both the "cold" number (fresh `python predict.py` subprocess per image —
exactly how this is graded) and the "warm" number (model preloaded, algorithm only —
what the cost-at-scale math is based on).

## Live demo

```bash
python demo_server.py
```

Open `http://localhost:5050` and allow camera access to see a live score update
roughly once a second, using the same `predict_array()` path as `predict.py`. Camera
access requires `localhost` (browsers block it over plain HTTP on other hosts).

## Requirements

- `numpy`, `opencv-python`, `pillow` — inference (`predict.py`)
- `scikit-learn` — training only (`train.py`)
- `flask` — live demo only (`demo_server.py`)
