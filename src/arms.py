"""Experimental arms: what image the detector sees.

A   original dark image          N  paired normal-light image
I   identity "enhancer" (sanity check: must equal A)
G   global gamma, one gamma chosen on dev
Mm  per-image gamma matched to the mean luma of enhancer m's output (added with enhancers)
Every arm returns an HxWx3 uint8 array, i.e. exactly what a lossless 8-bit PNG would hold.
"""
import numpy as np

LUMA_W = np.array([0.299, 0.587, 0.114])


def to_uint8(x):
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def mean_luma(img_uint8):
    """Mean sRGB luma in [0,1] (Eq. 2 of the proposal)."""
    return float((img_uint8.astype(np.float64) / 255.0 @ LUMA_W).mean())


def apply_gamma(img_uint8, gamma):
    if gamma == 1.0:
        return img_uint8.copy()
    return to_uint8((img_uint8.astype(np.float64) / 255.0) ** gamma)


def match_gamma(dark_uint8, target_luma, lo=1e-3, hi=1e3, iters=60):
    """Find gamma so that mean luma of dark**gamma equals target_luma (bisection on log gamma).

    Uses per-channel histograms, so each step costs 256 values instead of every pixel.
    Returns (gamma, reached): reached=False if even the smallest gamma is too dark
    (e.g. many pure-black pixels), in which case the closest gamma is used.
    """
    v = np.arange(256) / 255.0
    n = dark_uint8.shape[0] * dark_uint8.shape[1]
    hists = [np.bincount(dark_uint8[..., c].ravel(), minlength=256) / n for c in range(3)]

    def luma_at(g):
        return sum(w * (h * v ** g).sum() for w, h in zip(LUMA_W, hists))

    if luma_at(lo) < target_luma:
        return lo, False
    if luma_at(hi) > target_luma:
        return hi, False
    a, b = np.log(lo), np.log(hi)
    for _ in range(iters):
        m = (a + b) / 2
        if luma_at(np.exp(m)) > target_luma:   # too bright -> need larger gamma
            a = m
        else:
            b = m
    return float(np.exp((a + b) / 2)), True


def make_input(arm, dark, normal, cfg):
    """Return the detector input for one arm. Enhancer arms are added later."""
    if arm == "A":
        return dark
    if arm == "N":
        return normal
    if arm == "I":
        return dark.copy()
    if arm == "G":
        return apply_gamma(dark, float(cfg["tuned_on_dev"]["global_gamma"]))
    if arm.startswith("gamma_"):              # e.g. gamma_0.5, used to choose G on dev
        return apply_gamma(dark, float(arm.split("_", 1)[1]))
    raise ValueError(f"unknown arm {arm}")
