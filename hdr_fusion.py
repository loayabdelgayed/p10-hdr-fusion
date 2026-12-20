"""HDR exposure fusion with deghosting, built from a synthetic desert bracket.

The pipeline synthesises a ground-truth radiance map of a desert scene, renders a
three-exposure bracket of it through a known camera response curve, linearises
each frame again, weights every sample by how far it sits from clipping and from
the read-noise floor, merges the frames in radiance space, finds the region where
the frames disagree (a moving object) and drops the outlier frame there, then
tone-maps the fused radiance with a global curve.

Every number printed by ``--report`` is measured on the arrays this module just
produced; nothing is hard coded.

Typical use::

    python hdr_fusion.py --report
    python hdr_fusion.py --outdir outputs --docs docs
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

Array = np.ndarray

SCENE_H = 360
SCENE_W = 540
EXPOSURES: tuple[float, ...] = (0.02, 0.15, 1.2)
GAMMA = 2.2
CODE_MAX = 255.0
CLIP_CODE = 250.0          # at or above this code a sample holds no highlight detail
DARK_CODE = 3.0            # at or below this code a sample sits in the read-noise floor
GHOST_DECADES = 0.40       # log10 radiance gap before a frame counts as an outlier
GHOST_MIN_WEIGHT = 0.20    # a sample this unreliable cannot testify about disagreement
GHOST_MIN_BLOB = 40        # pixels; smaller disagreement blobs are sensor noise
NOISE_CODES = 1.2          # read noise, in 8-bit code units


# --------------------------------------------------------------------------- #
# Camera model
# --------------------------------------------------------------------------- #
def response_curve(exposure_value: Array | float) -> Array | float:
    """Known camera response: scene exposure (radiance x time) -> 8-bit code."""
    return CODE_MAX * np.clip(exposure_value, 0.0, 1.0) ** (1.0 / GAMMA)


def response_inverse(code: Array | float) -> Array | float:
    """Undo the response curve. Samples clipped at white saturate at 1.0."""
    return (np.clip(np.asarray(code, dtype=np.float64), 0.0, CODE_MAX) / CODE_MAX) ** GAMMA


def linearise(frame: Array) -> Array:
    """Linearised exposure values of one 8-bit frame (radiance x exposure time)."""
    return response_inverse(frame)


# --------------------------------------------------------------------------- #
# Synthetic scene
# --------------------------------------------------------------------------- #
def _smoothstep(edge0: float, edge1: float, x: Array) -> Array:
    """Hermite ramp from 0 at edge0 to 1 at edge1, clipped outside."""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_scene(
    height: int = SCENE_H,
    width: int = SCENE_W,
    object_uv: tuple[float, float] = (0.72, 0.68),
) -> Array:
    """Ground-truth scene radiance, ``(H, W, 3)`` float in arbitrary linear units.

    Sky, sun with glow, a ridged ground plane with sand-ripple texture, two
    boulders, and one bright object whose position the caller can move (that is
    the object that moves between exposures).
    """
    vv, uu = np.mgrid[0:height, 0:width]
    v = vv / (height - 1.0)
    u = uu / (width - 1.0)

    # Ground silhouette: two slow humps, same shape across the frame.
    ridge = 0.38 + 0.055 * np.sin(2.3 * np.pi * u + 0.6) + 0.018 * np.sin(5.4 * np.pi * u + 2.1)
    ground_mask = _smoothstep(-1.2, 1.2, (v - ridge) * height)

    # Sky: brighter towards the zenith, dimming into the horizon haze.
    sky_level = 1.55 + 0.55 * (1.0 - v / 0.42)
    horizon_dip = 1.0 - 0.30 * np.exp(-(((v - ridge) / 0.055) ** 2))
    sky = np.clip(sky_level * horizon_dip, 0.05, None)
    sky_rgb = sky[..., None] * np.array([1.10, 0.95, 0.74])

    # Sun: hard disc plus a wide glow.
    sun_cx, sun_cy = 0.68 * width, 0.115 * height
    sun_r = 0.055 * height
    dist = np.hypot(uu - sun_cx, vv - sun_cy)
    disc = _smoothstep(sun_r, sun_r - 2.0, dist)
    glow = 1.6 * np.exp(-((dist / (0.13 * height)) ** 2))
    sun = 2.45 * disc + glow
    sky_rgb = sky_rgb + sun[..., None] * np.array([1.00, 0.96, 0.86])

    # Ground: two ripple frequencies, brighter further down the slope.
    ripple = 1.0 + 0.16 * np.sin(2 * np.pi * 56 * u) * np.sin(2 * np.pi * 48 * v)
    ripple = ripple * (1.0 + 0.08 * np.sin(2 * np.pi * 97 * u + 1.1))
    shade = 0.80 + 0.45 * _smoothstep(ridge, ridge + 0.22, v)
    ground = 0.042 * ripple * shade

    # Boulders: ellipses lit like the ground but a few times brighter.
    for cx, cy, rx, ry, gain in (
        (0.220, 0.705, 0.115, 0.098, 7.5),
        (0.405, 0.735, 0.040, 0.052, 3.4),
    ):
        d = np.hypot((u - cx) / rx, (v - cy) / ry)
        m = _smoothstep(1.0, 0.94, d)
        ground = ground * (1.0 - m) + 0.042 * gain * ripple * m

    # The moving object: a small sunlit disc on the ground plane.
    od = np.hypot(uu - object_uv[0] * width, vv - object_uv[1] * height)
    om = _smoothstep(0.030 * height, 0.030 * height - 1.5, od)
    ground = ground * (1.0 - om) + 0.75 * om

    ground_rgb = ground[..., None] * np.array([1.15, 0.98, 0.75])
    return sky_rgb * (1.0 - ground_mask[..., None]) + ground_rgb * ground_mask[..., None]


def render_frame(
    scene: Array,
    exposure: float,
    noise_codes: float = NOISE_CODES,
    seed: int = 0,
) -> Array:
    """One 8-bit frame of the scene at this exposure, through the response curve."""
    rng = np.random.default_rng(seed)
    codes = response_curve(scene * exposure)
    sigma = noise_codes + 0.008 * codes          # read noise plus a little shot noise
    codes = codes + rng.normal(0.0, 1.0, codes.shape) * sigma
    return np.clip(np.round(codes), 0, CODE_MAX).astype(np.uint8)


def render_bracket(
    scene: Array,
    exposures: Sequence[float] = EXPOSURES,
    noise_codes: float = NOISE_CODES,
    seed: int = 0,
) -> list[Array]:
    """The three-exposure bracket, darkest first."""
    return [render_frame(scene, t, noise_codes, seed + i) for i, t in enumerate(exposures)]


# --------------------------------------------------------------------------- #
# Weights and radiance merge
# --------------------------------------------------------------------------- #
def sample_weights(frame: Array) -> Array:
    """Per-sample reliability: a hat that dies at both ends of the code range.

    A sample clipped at white carries no highlight information, and a sample
    sitting at the bottom of the range is mostly read noise, so both get zero
    weight instead of a small one.
    """
    c = np.asarray(frame, dtype=np.float64)
    w = 1.0 - ((c - 127.5) / 127.5) ** 2
    w = np.clip(w, 0.0, None)
    w = np.where(c >= CLIP_CODE, 0.0, w)
    w = np.where(c <= DARK_CODE, 0.0, w)
    return w


def merge_radiance(
    linear_frames: Sequence[Array],
    exposures: Sequence[float],
    weights: Sequence[Array],
) -> Array:
    """Weighted merge in radiance space: sum(w * L/t) / sum(w)."""
    num = np.zeros_like(linear_frames[0], dtype=np.float64)
    den = np.zeros_like(num)
    for lin, t, w in zip(linear_frames, exposures, weights):
        num += w * (lin / t)
        den += w
    radiance = num / np.maximum(den, 1e-9)

    # Where every frame clipped there is nothing to average: fall back to the
    # shortest exposure, which at least bounds the radiance from below.
    empty = den.max(axis=-1) <= 0.0
    if np.any(empty):
        radiance[empty] = (linear_frames[0] / exposures[0])[empty]
    return radiance


def _large_components(mask: Array, min_area: int) -> Array:
    """Drop connected components smaller than ``min_area`` pixels."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def detect_ghosts(
    linear_frames: Sequence[Array],
    exposures: Sequence[float],
    weights: Sequence[Array],
    decades: float = GHOST_DECADES,
    min_weight: float = GHOST_MIN_WEIGHT,
    min_blob: int = GHOST_MIN_BLOB,
) -> tuple[Array, Array]:
    """Find where the frames disagree, and which frame is the outlier there.

    Each frame gives a radiance estimate at every pixel. At each pixel one frame
    is tested against the consensus of the others: if at least two other frames
    are reliable, they agree with each other, and this frame's log10 radiance
    sits more than ``decades`` away, this frame is the outlier (the object
    moved). Pixels with fewer than two reliable witnesses are left alone, and
    disagreement blobs smaller than ``min_blob`` pixels are treated as sensor
    noise rather than a moving object.
    """
    stack = np.stack([lin / t for lin, t in zip(linear_frames, exposures)])
    logs = np.log10(np.maximum(stack, 1e-6))
    reliable = np.stack([(w >= min_weight).any(axis=-1) for w in weights])
    usable = np.stack([(w > 0.0).any(axis=-1) for w in weights])
    n_frames = len(stack)

    # One frame against the consensus of the rest: if the others agree with each
    # other and this one sits far away, this one is the outlier.
    flags = np.zeros(reliable.shape, dtype=bool)
    for i in range(n_frames):
        others = reliable.copy()
        others[i] = False
        count = others.sum(axis=0)
        masked = np.where(others[..., None], logs, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices are expected
            consensus = np.nanmedian(masked, axis=0)
            spread = np.nanmax(masked, axis=0) - np.nanmin(masked, axis=0)
        deviation = np.abs(logs[i] - consensus).max(axis=-1)
        flags[i] = (
            (count >= 2)
            & (np.nan_to_num(spread, nan=0.0).max(axis=-1) < decades)
            & (deviation > decades)
            & usable[i]
        )

    raw = flags.any(axis=0)
    # Keep only blobs big enough to be an object, then grow them back over the
    # object's anti-aliased edge.
    blob = _large_components(raw, min_blob)
    ghost = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    outliers = flags & ghost[None]
    return ghost, outliers


def fuse(
    frames: Sequence[Array],
    exposures: Sequence[float] = EXPOSURES,
    deghost: bool = True,
    decades: float = GHOST_DECADES,
) -> dict:
    """Full fusion: linearise, weight, (deghost), merge."""
    linear = [linearise(f) for f in frames]
    weights = [sample_weights(f) for f in frames]
    ghost = np.zeros(frames[0].shape[:2], dtype=bool)
    outliers = np.zeros((len(frames),) + frames[0].shape[:2], dtype=bool)

    if deghost:
        ghost, outliers = detect_ghosts(linear, exposures, weights, decades)
        weights = [np.where(o[..., None], 0.0, w) for w, o in zip(weights, outliers)]

    radiance = merge_radiance(linear, exposures, weights)
    return {
        "radiance": radiance,
        "linear": linear,
        "weights": weights,
        "ghost_mask": ghost,
        "outliers": outliers,
    }


# --------------------------------------------------------------------------- #
# Tone mapping
# --------------------------------------------------------------------------- #
def luminance(rgb: Array) -> Array:
    """Rec. 709 luminance of an (H, W, 3) array."""
    return np.asarray(rgb, dtype=np.float64) @ np.array([0.2126, 0.7152, 0.0722])


def tone_map(
    radiance: Array,
    key: float = 0.193,
    white: float = 6.2,
    gamma: float = GAMMA,
) -> Array:
    """Global Reinhard curve with a white point, then gamma encode to 8-bit.

    The scene is first scaled so its log-average luminance lands on ``key``, then
    compressed with the extended Reinhard operator and gamma encoded.
    """
    lum = luminance(radiance)
    log_average = float(np.exp(np.mean(np.log(np.maximum(lum, 1e-6)))))
    scale = key / max(log_average, 1e-6)
    scaled = scale * lum
    display = scaled * (1.0 + scaled / white**2) / (1.0 + scaled)
    gain = display / np.maximum(scaled, 1e-6)
    out = np.clip(scale * np.asarray(radiance, dtype=np.float64) * gain[..., None], 0.0, 1.0)
    return np.round(out ** (1.0 / gamma) * 255.0).astype(np.uint8)


def false_colour(radiance: Array) -> Array:
    """log10 radiance through the inferno map, as an 8-bit RGB preview."""
    log_lum = np.log10(np.maximum(luminance(radiance), 1e-6))
    lo, hi = np.percentile(log_lum, [1.0, 99.9])
    norm = np.clip((log_lum - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1])


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
def clipped_fraction(img: Array, level: float = 254.0) -> float:
    """Fraction of pixels with at least one channel at or above ``level``."""
    a = np.asarray(img, dtype=np.float64)
    return float(np.mean(a.max(axis=-1) >= level))


def image_entropy(img: Array, bins: int = 256) -> float:
    """Shannon entropy (bits) of the whole-frame luminance histogram."""
    lum = np.clip(luminance(img), 0.0, 255.999)
    hist, _ = np.histogram(lum, bins=bins, range=(0.0, 256.0))
    p = hist / max(int(hist.sum()), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def local_entropy(img: Array, window: int = 33, bins: int = 32) -> Array:
    """Per-pixel Shannon entropy (bits) of the luminance histogram in a window."""
    lum = np.clip(luminance(img), 0.0, 255.999)
    index = np.minimum((lum / 256.0 * bins).astype(np.int32), bins - 1)
    entropy = np.zeros(lum.shape, dtype=np.float64)
    for b in range(bins):
        occupancy = (index == b).astype(np.float32)
        p = cv2.boxFilter(
            occupancy, -1, (window, window), normalize=True, borderType=cv2.BORDER_REFLECT
        ).astype(np.float64)
        entropy -= np.where(p > 0.0, p * np.log2(np.maximum(p, 1e-12)), 0.0)
    return entropy


def local_contrast(img: Array, window: int = 33) -> Array:
    """Per-pixel RMS contrast (std of luminance) in a window."""
    lum = luminance(img)
    ksize = (window, window)
    mean = cv2.boxFilter(lum, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.boxFilter(lum * lum, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))


def radiance_error(estimate: Array, truth: Array, mask: Array | None = None) -> float:
    """Mean absolute log10 radiance error, in decades."""
    err = np.abs(np.log10(np.maximum(estimate, 1e-6)) - np.log10(np.maximum(truth, 1e-6)))
    if mask is None:
        return float(err.mean())
    values = err[mask]
    return float(values.mean()) if values.size else float("nan")


def mae(a: Array, b: Array) -> float:
    """Mean absolute error between two 8-bit images, in code values."""
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).mean())


def shadow_mask(truth: Array, threshold: float = 0.08, erode: int = 3) -> Array:
    """Ground-plane pixels: where the true radiance is far below the sky."""
    mask = (luminance(truth) < threshold).astype(np.uint8)
    if erode > 0:
        kernel = np.ones((2 * erode + 1, 2 * erode + 1), np.uint8)
        mask = cv2.erode(mask, kernel)
    return mask.astype(bool)


def ghost_mask_dilated(ghost: Array, pixels: int = 2) -> Array:
    """Ghost mask grown a little so the statistic is not dominated by its edge."""
    kernel = np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8)
    return cv2.dilate(ghost.astype(np.uint8), kernel).astype(bool)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
@dataclass
class Report:
    """Everything the README quotes, measured once on one bracket."""

    exposures: tuple[float, ...]
    clipped: dict[str, float]
    shadow_entropy: dict[str, float]
    shadow_contrast: dict[str, float]
    image_entropy: dict[str, float]
    radiance_decades: dict[str, float]
    tone_mae: dict[str, float]
    ghost_pixels: int
    shadow_pixels: int

    def as_text(self) -> str:
        def rows(d: dict[str, float], fmt: str, scale: float = 1.0) -> list[str]:
            return [
                f"  {k:<26}{fmt.format(v * scale) if np.isfinite(v) else 'n/a'}"
                for k, v in d.items()
            ]

        out = ["HDR fusion report", "=" * 62, ""]
        out.append("Clipped at white (% of pixels)")
        out += rows(self.clipped, "{:.2f} %", scale=100.0)
        out.append("")
        out.append("Shadow region: local entropy (bits) and RMS contrast (codes)")
        for k in self.shadow_entropy:
            out.append(
                f"  {k:<26}{self.shadow_entropy[k]:.3f} bits   {self.shadow_contrast[k]:.2f} codes"
            )
        out.append("")
        out.append("Whole-image entropy (bits)")
        out += rows(self.image_entropy, "{:.3f}")
        out.append("")
        out.append("Radiance error against ground truth (decades)")
        out += rows(self.radiance_decades, "{:.4f}")
        out.append("")
        out.append("Tone-mapped MAE against tone-mapped ground truth (codes)")
        out += rows(self.tone_mae, "{:.2f}")
        out.append("")
        out.append(
            f"ghost pixels: {self.ghost_pixels}   shadow pixels: {self.shadow_pixels}"
        )
        return "\n".join(out)


def measure(
    frames: Sequence[Array],
    truth: Array,
    exposures: Sequence[float] = EXPOSURES,
    deghost: bool = True,
    key: float = 0.193,
) -> tuple[Report, dict, dict, Array]:
    """Run the fusion twice (with and without deghosting) and measure everything.

    `key` is the tone-mapping key every scored image is tone-mapped at, so a real
    frame can be measured at the key it is actually delivered at.
    """
    fused_yes = fuse(frames, exposures, deghost=deghost)
    fused_no = fuse(frames, exposures, deghost=False)

    truth_tone = tone_map(truth, key=key)
    dark_tone = frames[0]
    bright_tone = frames[-1]

    shadow = shadow_mask(truth)
    ghost = ghost_mask_dilated(fused_yes["ghost_mask"])
    labels = {"darkest input": 0, "brightest input": len(frames) - 1}

    clipped = {name: clipped_fraction(frames[i]) for name, i in labels.items()}
    clipped["fused output"] = clipped_fraction(tone_map(fused_yes["radiance"], key=key))

    ent_map = {name: local_entropy(frames[i]) for name, i in labels.items()}
    ent_map["fused output"] = local_entropy(tone_map(fused_yes["radiance"], key=key))
    ent_map["ground truth"] = local_entropy(truth_tone)

    con_map = {name: local_contrast(frames[i]) for name, i in labels.items()}
    con_map["fused output"] = local_contrast(tone_map(fused_yes["radiance"], key=key))
    con_map["ground truth"] = local_contrast(truth_tone)

    img_ent = {name: image_entropy(frames[i]) for name, i in labels.items()}
    img_ent["fused output"] = image_entropy(tone_map(fused_yes["radiance"], key=key))
    img_ent["ground truth"] = image_entropy(truth_tone)

    decades = {
        "whole frame": radiance_error(fused_yes["radiance"], truth),
        "whole frame, no deghost": radiance_error(fused_no["radiance"], truth),
        "shadow region": radiance_error(fused_yes["radiance"], truth, shadow),
        "ghost region, deghosted": radiance_error(fused_yes["radiance"], truth, ghost),
        "ghost region, no deghost": radiance_error(fused_no["radiance"], truth, ghost),
    }

    tone_mae = {
        "fused output": mae(tone_map(fused_yes["radiance"], key=key), truth_tone),
        "darkest input": mae(dark_tone, truth_tone),
        "brightest input": mae(bright_tone, truth_tone),
    }

    report = Report(
        exposures=tuple(exposures),
        clipped=clipped,
        shadow_entropy={k: float(v[shadow].mean()) for k, v in ent_map.items()},
        shadow_contrast={k: float(v[shadow].mean()) for k, v in con_map.items()},
        image_entropy=img_ent,
        radiance_decades=decades,
        tone_mae=tone_mae,
        ghost_pixels=int(ghost.sum()),
        shadow_pixels=int(shadow.sum()),
    )
    return report, fused_yes, fused_no, truth_tone


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _panel(fig, x: float, y: float, w: float, h: float, img: Array, title: str, size: float = 11.0):
    ax = fig.add_axes([x, y, w, h])
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=size, pad=5.0)
    return ax


def make_pipeline_figure(
    frames: Sequence[Array],
    fused: dict,
    result: Array,
    path: str,
    exposures: Sequence[float] = EXPOSURES,
) -> str:
    """docs/pipeline.png: darkest input, brightest input, radiance, result."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(17.0, 3.6), dpi=140)
    panels = [
        (frames[0], f"input: darkest exposure ({exposures[0]:g})"),
        (frames[-1], f"input: brightest exposure ({exposures[-1]:g})"),
        (false_colour(fused["radiance"]), "intermediate: merged radiance, log10 false colour"),
        (result, "result: fused + tone-mapped"),
    ]
    for i, (img, title) in enumerate(panels):
        _panel(fig, 0.0025 + i * 0.2500, 0.115, 0.2454, 0.770, img, title)
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return path


def make_ghost_figure(
    fused_yes: dict,
    fused_no: dict,
    truth_tone: Array,
    path: str,
    box: tuple[float, float, float, float] = (0.44, 0.86, 0.50, 0.90),
) -> str:
    """docs/ghost_removal.png: the mask and the crop with and without deghosting."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with_ghost = tone_map(fused_yes["radiance"])
    without = tone_map(fused_no["radiance"])
    h, w = with_ghost.shape[:2]
    r0, r1 = int(box[2] * h), int(box[3] * h)
    c0, c1 = int(box[0] * w), int(box[1] * w)

    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    mask_rgb[fused_yes["ghost_mask"]] = (255, 235, 120)

    # Outline the ghost on the un-deghosted crop so the artefact is easy to spot.
    without = without.copy()
    contours, _ = cv2.findContours(
        fused_yes["ghost_mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(without, contours, -1, (255, 70, 70), 1)

    panels = [
        (mask_rgb[r0:r1, c0:c1], "ghost mask: where the frames disagree"),
        (without[r0:r1, c0:c1], "crop: merged without deghosting"),
        (with_ghost[r0:r1, c0:c1], "crop: merged with deghosting"),
        (truth_tone[r0:r1, c0:c1], "crop: ground truth, tone-mapped"),
    ]
    fig = plt.figure(figsize=(17.0, 3.6), dpi=140)
    for i, (img, title) in enumerate(panels):
        _panel(fig, 0.0025 + i * 0.2500, 0.115, 0.2454, 0.770, img, title)
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def make_real_figure(
    frames: Sequence[Array],
    fused: dict,
    result: Array,
    photo: Array,
    path: str,
    exposures: Sequence[float] | None = None,
) -> str:
    """docs/fusion_real.png: the source photograph, the derived bracket, the fusion."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exposures = REAL_EXPOSURES if exposures is None else exposures
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 8.2))
    axes[0, 0].imshow(photo.astype(np.uint8))
    axes[0, 0].set_title("real photograph (the source)", fontsize=11)
    for i, (frame, t) in enumerate(zip(frames, exposures)):
        ax = axes[0, i + 1]
        ax.imshow(frame)
        rel = t / exposures[len(exposures) // 2]
        ax.set_title(f"derived frame, {rel:+.0f} stops" if False else
                     f"derived frame, {np.log2(rel):+.0f} EV", fontsize=11)
    for ax in axes[0]:
        ax.axis("off")

    axes[1, 0].imshow(result)
    axes[1, 0].set_title("fused and tone-mapped", fontsize=11)
    axes[1, 1].imshow(false_colour(fused["radiance"]))
    axes[1, 1].set_title("fused radiance (false colour, log)", fontsize=11)
    axes[1, 2].imshow(np.clip(sample_weights(frames[-1]), 0, 1), cmap="magma")
    axes[1, 2].set_title(f"weights of the {np.log2(exposures[-1] / exposures[1]):+.0f} EV frame",
                         fontsize=11)
    axes[1, 3].imshow(np.clip(sample_weights(frames[0]), 0, 1), cmap="magma")
    axes[1, 3].set_title(f"weights of the {np.log2(exposures[0] / exposures[1]):+.0f} EV frame",
                         fontsize=11)
    for ax in axes[1]:
        ax.axis("off")

    fig.suptitle("Project 10 on a real photograph: the bracket is derived from one capture, "
                 "not shot as a bracket", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Real photograph: a bracket derived from one real capture
# --------------------------------------------------------------------------- #
REAL_DIR = os.path.join("data", "real")
REAL_PHOTO = "sunset.jpg"
# Exposures of the derived bracket, relative to the photograph's own exposure.
REAL_EXPOSURES: tuple[float, ...] = (0.25, 1.0, 4.0)
# The rendered scene is tone-mapped at key 0.193. A real sunset averages much
# darker, so that key over-exposes it: this is the value chosen for the real path
# on a reference-free criterion (clipping fraction and entropy), not on the error.
REAL_KEY = 0.05


def load_real_photo(path: str | None = None, root: str = REAL_DIR) -> Array:
    """One real photograph as an (H, W, 3) RGB float array in 0..255."""
    full = path or os.path.join(root, REAL_PHOTO)
    bgr = cv2.imread(full, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read the real photograph at {full!r}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64)


def photo_to_radiance(rgb: Array, gamma: float = GAMMA,
                      percentile: float = 99.9) -> Array:
    """Relative scene radiance recovered from one tone-mapped photograph.

    The photograph has already been through the camera's own tone curve, so the
    only honest recovery is to undo a plain power law on the code values and call
    the result relative radiance. Everything above `percentile` is scaled to 1.0,
    which fixes the exposure the bracket is expressed against.

    This is the weak point of deriving a bracket instead of shooting one, and the
    README says so: a single 8-bit frame quantises the shadows to a couple of code
    values, so the radiance recovered there is coarse no matter what the fusion
    does with it.
    """
    radiance = (np.clip(np.asarray(rgb, dtype=np.float64), 0.0, CODE_MAX) / CODE_MAX) ** gamma
    peak = float(np.percentile(radiance, percentile))
    return radiance / max(peak, 1e-9)


def derive_bracket(radiance: Array, exposures: Sequence[float] = REAL_EXPOSURES,
                   noise_codes: float = NOISE_CODES, seed: int = 0) -> list[Array]:
    """Shoot the bracket the camera would have taken of this radiance map.

    The same `render_frame()` the synthetic path uses: response curve, read noise,
    shot noise, 8-bit quantisation. The exposures are relative to the photograph's
    own, so the middle frame reproduces the source and the other two are two stops
    under and over it.
    """
    return [render_frame(radiance, t, noise_codes, seed + i)
            for i, t in enumerate(exposures)]


def run_real(
    photo_path: str | None = None,
    outdir: str | None = None,
    docs: str | None = None,
    deghost: bool = True,
    seed: int = 0,
    noise: float = NOISE_CODES,
) -> tuple[Report, dict, dict, Array, list[Array], Array]:
    """Derive a bracket from one real photograph, fuse it, measure it."""
    photo = load_real_photo(photo_path)
    truth = photo_to_radiance(photo)
    frames = derive_bracket(truth, REAL_EXPOSURES, noise, seed)

    report, fused_yes, fused_no, truth_tone = measure(frames, truth, REAL_EXPOSURES, deghost,
                                                     key=REAL_KEY)
    result = tone_map(fused_yes["radiance"], key=REAL_KEY)

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        for i, t in enumerate(REAL_EXPOSURES):
            cv2.imwrite(os.path.join(outdir, f"real_frame_{t:g}.png"), frames[i][:, :, ::-1])
        cv2.imwrite(os.path.join(outdir, "real_fused.png"), result[:, :, ::-1])
        cv2.imwrite(os.path.join(outdir, "real_source.png"), photo[:, :, ::-1].astype(np.uint8))
        with open(os.path.join(outdir, "report_real.txt"), "w", encoding="utf-8") as handle:
            handle.write(report.as_text() + "\n")

    if docs:
        os.makedirs(docs, exist_ok=True)
        make_real_figure(frames, fused_yes, result, photo,
                         os.path.join(docs, "fusion_real.png"), REAL_EXPOSURES)
    return report, fused_yes, fused_no, truth_tone, frames, photo


def run(
    outdir: str | None = None,
    docs: str | None = None,
    deghost: bool = True,
    seed: int = 0,
    noise: float = NOISE_CODES,
) -> tuple[Report, dict, dict, Array, list[Array]]:
    """Build the bracket, fuse it, measure it, and optionally write the artefacts."""
    truth = build_scene()
    moving = build_scene(object_uv=(0.55, 0.62))     # the object before it moved
    frames = render_bracket(truth, EXPOSURES, noise, seed)
    frames[0] = render_frame(moving, EXPOSURES[0], noise, seed)

    report, fused_yes, fused_no, truth_tone = measure(frames, truth, EXPOSURES, deghost)
    result = tone_map(fused_yes["radiance"])

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        for i, t in enumerate(EXPOSURES):
            cv2.imwrite(os.path.join(outdir, f"frame_{t:g}.png"), frames[i][:, :, ::-1])
        cv2.imwrite(os.path.join(outdir, "fused_tone_mapped.png"), result[:, :, ::-1])
        cv2.imwrite(
            os.path.join(outdir, "ghost_mask.png"),
            (fused_yes["ghost_mask"].astype(np.uint8) * 255),
        )
        with open(os.path.join(outdir, "report.txt"), "w", encoding="utf-8") as handle:
            handle.write(report.as_text() + "\n")

    if docs:
        os.makedirs(docs, exist_ok=True)
        make_pipeline_figure(
            frames, fused_yes, result, os.path.join(docs, "pipeline.png"), EXPOSURES
        )
        make_ghost_figure(
            fused_yes, fused_no, truth_tone, os.path.join(docs, "ghost_removal.png")
        )
    return report, fused_yes, fused_no, truth_tone, frames


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HDR exposure fusion with deghosting")
    parser.add_argument("--outdir", default=None, help="write frames, result and report here")
    parser.add_argument("--docs", default=None, help="write the README figures here")
    parser.add_argument("--report", action="store_true", help="print the measured report")
    parser.add_argument("--no-deghost", action="store_true", help="skip ghost detection")
    parser.add_argument("--seed", type=int, default=0, help="noise seed")
    parser.add_argument("--noise", type=float, default=NOISE_CODES, help="read noise in codes")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--source", choices=("synthetic", "real"), default="synthetic",
                        help="the rendered scene (default) or the real photograph in --real-dir")
    parser.add_argument("--real-dir", default=REAL_DIR,
                        help="folder holding the real photograph")
    parser.add_argument("--key", type=float, default=None,
                        help="tone-mapping key for the real path (default 0.05)")
    args = parser.parse_args(argv)

    if args.source == "real":
        report, fused, _, _, _, photo = run_real(
            photo_path=os.path.join(args.real_dir, REAL_PHOTO),
            outdir=args.outdir,
            docs=args.docs,
            deghost=not args.no_deghost,
            seed=args.seed,
            noise=args.noise,
        )
        if args.key is not None:
            result = tone_map(fused["radiance"], key=args.key)
            if args.outdir:
                cv2.imwrite(os.path.join(args.outdir, "real_fused.png"), result[:, :, ::-1])
        if args.json:
            print(json.dumps({
                "source": "real photograph, bracket derived from it",
                "exposures": list(report.exposures),
                "clipped_percent": {k: round(v * 100, 3) for k, v in report.clipped.items()},
                "shadow_entropy": report.shadow_entropy,
                "shadow_contrast": report.shadow_contrast,
                "image_entropy": report.image_entropy,
                "radiance_decades": report.radiance_decades,
                "tone_mae": report.tone_mae,
                "ghost_pixels": report.ghost_pixels,
                "shadow_pixels": report.shadow_pixels,
                "key": REAL_KEY if args.key is None else args.key,
            }, indent=2))
        else:
            print(report.as_text())
        return 0

    report, fused, _, _, _ = run(
        outdir=args.outdir,
        docs=args.docs,
        deghost=not args.no_deghost,
        seed=args.seed,
        noise=args.noise,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "exposures": list(report.exposures),
                    "clipped_percent": {k: round(v * 100, 3) for k, v in report.clipped.items()},
                    "shadow_entropy": report.shadow_entropy,
                    "shadow_contrast": report.shadow_contrast,
                    "image_entropy": report.image_entropy,
                    "radiance_decades": report.radiance_decades,
                    "tone_mae": report.tone_mae,
                    "ghost_pixels": report.ghost_pixels,
                    "shadow_pixels": report.shadow_pixels,
                },
                indent=2,
            )
        )
    else:
        print(report.as_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
