"""
Feature extraction for "real photo" vs "photo of a screen" classification.

Each function below turns one image into a handful of numbers that describe
a physical property of how the photo was captured. We don't try to recognise
WHAT is in the photo -- only HOW it was captured (moire, glare, color cast,
blur pattern, texture). That's what generalises to unseen objects.

All functions take a BGR image (as loaded by cv2.imread) and return floats.
"""

import cv2
import numpy as np


def _to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _resize_max_dim(img, max_dim=800):
    """
    Phone photos come in at ~4000x6000px. color_stats and glare_ratio are
    plain statistical aggregates (means, pixel-fraction counts) that don't
    need native resolution, and previously ran on the full-size image,
    which was a chunk of the ~300ms/image latency. Resizing just those two
    down to a moderate size (see call sites) cut extraction time nearly in
    half with no accuracy loss. global_sharpness and flash_compactness are
    NOT resized -- see their own docstrings for why.
    """
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def moire_score(img, resize_to=512):
    """
    Screens have a regular subpixel grid. When photographed, that grid
    interferes with the camera's own sensor grid and produces a moire
    pattern: extra energy concentrated in a ring/peaks in the frequency
    domain, away from the center (which just holds smooth low-frequency
    content everyone has).

    We take the 2D FFT of the grayscale image, look at the magnitude
    spectrum, and measure how much energy sits in the mid-high frequency
    band relative to total energy. Real photos: fairly smooth falloff.
    Screen photos: a bump / concentrated peaks in that band.
    """
    gray = _to_gray(img)
    gray = cv2.resize(gray, (resize_to, resize_to))
    gray = gray.astype(np.float32) / 255.0

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = min(cx, cy)

    # low band: DC + smooth content (ignore, everyone has this)
    low_mask = r < 0.15 * max_r
    # mid-high band: where moire energy shows up
    mid_mask = (r >= 0.15 * max_r) & (r < 0.6 * max_r)

    total_energy = magnitude.sum() + 1e-8
    mid_energy = magnitude[mid_mask].sum()

    # also capture peakiness: max value in mid band relative to mean
    # (real moire shows sharp peaks, not just diffuse energy)
    mid_vals = magnitude[mid_mask]
    peakiness = (mid_vals.max() / (mid_vals.mean() + 1e-8)) if mid_vals.size else 0.0

    return {
        "moire_energy_ratio": float(mid_energy / total_energy),
        "moire_peakiness": float(peakiness),
    }


def blur_uniformity(img):
    """
    Real scenes have natural depth: some parts sharper, some blurrier
    (depth of field, motion, focus falloff). A photo of a flat screen is
    optically "flat" -- the whole surface is the same distance from the
    camera. We keep the raw Laplacian-variance sharpness as a signal.

    NOTE (honesty caveat, see NOTE.md): on our data this raw value turned
    out to be one of the stronger discriminating features, but it's
    partly a proxy for subject distance/content (landscapes vs. close-up
    screens), not a pure capture artifact -- the grid-based
    "uniformity-of-sharpness" version we tried first (splitting into a
    4x4 grid and measuring variance-of-variance) had ~random single-
    feature AUC (0.52) on our real dataset and was dropped.

    NOTE (resolution-sensitive, deliberately NOT resized): unlike
    color_stats/glare_ratio below, Laplacian variance genuinely needs
    native resolution -- resizing to 1200px dropped this feature's
    single-feature AUC from 0.79 to 0.56. It's ~15ms/image even at full
    ~20MP phone-photo resolution, so we just pay that cost.
    """
    gray = _to_gray(img)
    global_sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    return {"global_sharpness": float(global_sharpness)}


def color_stats(img):
    """
    Screens emit light through RGB subpixels with their own color profile,
    often producing a subtle blue/cyan cast compared to real-world
    lighting reflected off objects.

    NOTE: mean saturation was also tried here and dropped -- it tested at
    ~random single-feature AUC (0.51) on our real dataset, unlike the
    synthetic smoke test where it looked useful.
    """
    img = _resize_max_dim(img, max_dim=1200)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    b, g, r = cv2.split(img.astype(np.float32))

    return {
        "blue_bias": float((b.mean() - r.mean()) / 255.0),
        "hue_entropy": float(_entropy(h)),
    }


def flash_hotspot(img):
    """
    A phone re-photographing a screen or glossy printout very often
    catches its own flash/reflection as a single bright, compact,
    low-saturation blob (glare). Real-world bright spots (sky, water
    glints, light bulbs) tend to be either large diffuse regions or
    scattered small speckles, not one crisp near-circular blob.

    We find connected components of "blown out" pixels and score the
    *compactness* (isoperimetric ratio, 1.0 = perfect circle) of the
    largest one -- a much stronger signal on our data (single-feature
    AUC 0.81) than the raw fraction of bright pixels alone (AUC 0.55,
    see glare_ratio below).

    NOTE (resolution-sensitive, deliberately NOT resized): the blob-shape
    compactness measurement degrades noticeably under resize (0.81 AUC
    at native resolution vs 0.72-0.78 resized) -- fine glare-blob edges
    matter here. ~15ms/image at full resolution.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = ((v > 235) & (s < 50)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return {"flash_compactness": 0.0}

    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = int(np.argmax(areas)) + 1
    comp_mask = (labels == idx).astype(np.uint8)
    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"flash_compactness": 0.0}

    perimeter = cv2.arcLength(contours[0], True)
    area = float(areas.max())
    compactness = (4 * np.pi * area) / (perimeter ** 2 + 1e-8) if perimeter > 0 else 0.0
    return {"flash_compactness": float(compactness)}


def autocorr_grid_peak(img, resize_to=512):
    """
    A screen's subpixel grid is a near-perfect geometric lattice; natural
    repeating textures (crop rows, foliage, tiled floors -- the main
    confound we found for moire_score, see NOTE.md) are only ever
    *quasi*-periodic. The 2D autocorrelation of a high-pass-filtered
    lattice has a sharp, high secondary peak at the lattice spacing;
    natural texture's autocorrelation peak in the same ring is weaker
    and less sharp.
    """
    gray = _to_gray(img)
    gray = cv2.resize(gray, (resize_to, resize_to)).astype(np.float32)
    highpass = gray - cv2.GaussianBlur(gray, (0, 0), sigmaX=2)

    f = np.fft.fft2(highpass)
    autocorr = np.fft.ifft2(f * np.conj(f)).real
    autocorr = np.fft.fftshift(autocorr)
    autocorr /= autocorr.max() + 1e-8

    h, w = autocorr.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    # exclude the trivial center peak (always 1.0), look at nearby ring
    ring = (r > 4) & (r < 60)

    return {"autocorr_peak": float(autocorr[ring].max())}


def _entropy(channel, bins=32):
    hist, _ = np.histogram(channel, bins=bins, range=(0, 256))
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-8)
    hist = hist[hist > 0]
    return float(-(hist * np.log2(hist)).sum())


def edge_line_density(img):
    """
    Photographing a screen/monitor/phone often includes a straight bezel
    edge somewhere in frame, or the photo is dominated by long straight
    lines (screen border, printed page border). We use Canny edges + a
    Hough line transform to count strong straight lines.
    """
    gray = _to_gray(img)
    gray = cv2.resize(gray, (512, 512))
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.mean() / 255.0

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                             minLineLength=100, maxLineGap=10)
    n_lines = 0 if lines is None else len(lines)

    return {
        "edge_density": float(edge_density),
        "strong_line_count": float(n_lines),
    }


def glare_ratio(img):
    """
    Glossy screens produce specular highlights (small very-bright,
    low-saturation blown-out spots) more often than typical real scenes.
    """
    img = _resize_max_dim(img, max_dim=1200)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    bright_mask = (v > 240) & (s < 40)
    return {"glare_ratio": float(bright_mask.mean())}


def texture_lbp(img, radius=1, n_points=8):
    """
    Local Binary Pattern-ish texture descriptor. Screens have a very fine,
    regular repeating micro-texture (subpixel grid) that differs from the
    texture statistics of most real-world materials at the same scale.
    We use a lightweight manual LBP (no extra dependency needed).
    """
    gray = _to_gray(img)
    gray = cv2.resize(gray, (256, 256)).astype(np.int32)

    center = gray[radius:-radius, radius:-radius]
    lbp = np.zeros_like(center)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
               (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = gray[radius + dy: gray.shape[0] - radius + dy,
                         radius + dx: gray.shape[1] - radius + dx]
        lbp |= ((neighbor >= center).astype(np.int32) << bit)

    hist, _ = np.histogram(lbp, bins=32, range=(0, 256))
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-8)

    return {"lbp_entropy": float(_entropy_from_hist(hist))}


def _entropy_from_hist(hist):
    h = hist[hist > 0]
    return float(-(h * np.log2(h)).sum())


def noise_residual_periodicity(img, resize_to=600):
    """
    A real camera sensor demosaics its Bayer color filter array once,
    leaving a fine, largely content-independent noise fingerprint even in
    flat regions. A screen recapture re-photographs pixels that were
    *already* demosaiced/denoised/compressed once by the original camera
    and then displayed -- so the recapturing camera demosaics a second
    time on top of the screen's own subpixel grid.

    We isolate that fingerprint by denoising (median filter) and taking
    the residual (original - denoised), which -- unlike moire_score or
    autocorr_grid_peak, both computed on raw high-passed intensity --
    strips out scene *content* first. A natural periodic texture (crop
    rows, tiled floors: the main confound we found for the other
    frequency features, see NOTE.md) lives in the content layer and gets
    removed by the denoiser, so it shouldn't leak into this residual the
    way it leaks into the other moire-ish features. What's left is
    measured the same way as autocorr_grid_peak: how sharp the strongest
    secondary autocorrelation peak is.
    """
    gray = _to_gray(img)
    gray = cv2.resize(gray, (resize_to, resize_to)).astype(np.float32)
    denoised = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    residual = gray - denoised

    f = np.fft.fft2(residual)
    autocorr = np.fft.ifft2(f * np.conj(f)).real
    autocorr = np.fft.fftshift(autocorr)
    autocorr /= autocorr.max() + 1e-8

    h, w = autocorr.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    ring = (r > 2) & (r < 40)

    return {"residual_periodicity": float(autocorr[ring].max())}


def extract_features(img):
    """
    Runs all feature groups and returns one flat dict.
    This is the single entry point predict.py and train.py both call.

    NOTE: we deliberately do NOT downsize the image once up front here.
    An early resize (tried: max dimension 800px) acts as a strong
    antialiasing blur and quietly destroyed the fine sensor-noise/
    subpixel detail moire_score, autocorr_grid_peak, residual_periodicity,
    global_sharpness, and flash_compactness all depend on -- cross-
    validated accuracy dropped from 86.7% to 72.4% when we tried it
    (residual_periodicity's importance went to exactly 0). Each function
    resizes internally instead, sized for what it specifically needs:
    color_stats/glare_ratio (plain statistical aggregates) get a moderate
    resize since that's cheap and doesn't hurt them; global_sharpness and
    flash_compactness are left at native resolution since both measurably
    need it; the rest already had their own fixed internal resize targets
    (512/600/256px) from the start.
    """
    feats = {}
    feats.update(moire_score(img))
    feats.update(blur_uniformity(img))
    feats.update(color_stats(img))
    feats.update(edge_line_density(img))
    feats.update(glare_ratio(img))
    feats.update(texture_lbp(img))
    feats.update(flash_hotspot(img))
    feats.update(autocorr_grid_peak(img))
    feats.update(noise_residual_periodicity(img))
    return feats


FEATURE_NAMES = [
    "moire_energy_ratio", "moire_peakiness",
    "global_sharpness",
    "blue_bias", "hue_entropy",
    "edge_density", "strong_line_count",
    "glare_ratio",
    "lbp_entropy",
    "flash_compactness",
    "autocorr_peak",
    "residual_periodicity",
]


def features_to_vector(feats):
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float32)
