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


class ArmMaker:
    """Builds the detector input for every arm of one image, caching enhancer outputs.

    Arms:
      A, N, I, G, gamma_<g>      as above
      Z, S, E                    enhancers (S uses the SCI weight from the config)
      M_Z, M_S, M_E              gamma matched to the mean luma of that enhancer's output
      S_easy, S_medium, S_difficult   SCI weight ablation
      E1                         extension: Zero-DCE++ followed by OpenCV non-local-means denoising
    """

    def __init__(self, cfg, device=None):
        self.cfg, self.device = cfg, device
        self.enh = {}
        self.gamma_log = {}          # arm -> (gamma, reached) for the current image

    def _enhancer(self, key):
        if key not in self.enh:
            from src.enhancers import Enhancer
            if key.startswith("S_"):
                self.enh[key] = Enhancer("S", self.device, sci_weight=key.split("_", 1)[1])
            elif key == "S":
                self.enh[key] = Enhancer("S", self.device, sci_weight=self.cfg["tuned_on_dev"]["sci_weight"])
            else:
                self.enh[key] = Enhancer(key, self.device)
        return self.enh[key]

    def new_image(self, dark, normal):
        self.dark, self.normal, self.cache, self.gamma_log = dark, normal, {}, {}

    def get(self, arm):
        if arm in self.cache:
            return self.cache[arm]
        d = self.dark
        if arm == "A":
            x = d
        elif arm == "N":
            x = self.normal
        elif arm == "I":
            x = d.copy()
        elif arm == "G":
            x = apply_gamma(d, float(self.cfg["tuned_on_dev"]["global_gamma"]))
        elif arm.startswith("gamma_"):
            x = apply_gamma(d, float(arm.split("_", 1)[1]))
        elif arm in ("Z", "S", "E") or arm.startswith("S_"):
            x = self._enhancer(arm)(d)
        elif arm.startswith("M_"):
            target = mean_luma(self.get(arm[2:]))
            g, reached = match_gamma(d, target)
            self.gamma_log[arm] = (g, reached)
            x = apply_gamma(d, g)
        elif arm == "E1" or arm.startswith("E1_h"):      # E1_h5 = E1 with strength 5 (dev tuning)
            import cv2
            h = float(arm[4:]) if arm.startswith("E1_h") else float(self.cfg["extension"]["nlm_h"])
            # Known quirk (kept so the committed E1 numbers reproduce): OpenCV assumes BGR input and
            # converts to L*a*b* internally; we pass RGB, so its luminance/colour split uses swapped
            # R/B weights. Output channel order is unchanged (the conversion is undone symmetrically).
            x = cv2.fastNlMeansDenoisingColored(self.get("Z"), None, h, h, 7, 21)
        else:
            raise ValueError(f"unknown arm {arm}")
        self.cache[arm] = x
        return x


def make_input(arm, dark, normal, cfg):
    """Single-arm helper (no enhancers); used by the sanity checks."""
    m = ArmMaker(cfg)
    m.new_image(dark, normal)
    return m.get(arm)
