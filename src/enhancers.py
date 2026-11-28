"""The three public low-light enhancers, run with their released weights (no training).

Z  Zero-DCE++    https://github.com/Li-Chongyi/Zero-DCE_extension  (CC BY-NC 4.0, research only)
S  SCI (CVPR22)  https://github.com/vis-opt-group/SCI               weights: easy / medium / difficult
E  EnlightenGAN  https://github.com/VITA-Group/EnlightenGAN, via the ONNX conversion of the
                 released generator at https://github.com/arsenyinfo/EnlightenGAN-inference (MIT)

The repos are cloned at fixed commits into work/third_party (never committed here) and the
weight files are checked against SHA-256 checksums, so everyone runs exactly the same models.
Every enhancer takes and returns an HxWx3 uint8 RGB array of the same size.

What we reimplemented vs reused:
  * Zero-DCE++ network: copied from the official model.py (same layers, same weight names).
    One change: the official test script crops images to a multiple of scale_factor=12;
    we instead resize the curve map back to the exact input size, so no pixels are lost.
  * SCI: copied EnhanceNetwork + Finetunemodel.forward (output r = clamp(x / illumination, 0, 1)).
  * EnlightenGAN: the ONNX model and its padding/pre/post-processing are used as released.
"""
import hashlib, os, subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import WORK

THIRD = os.path.join(WORK, "third_party")
REPOS = {
    "zdce": ("https://github.com/Li-Chongyi/Zero-DCE_extension.git", "09f202b690f82da939b8e6ec8535960ae97ad8bd"),
    "sci": ("https://github.com/vis-opt-group/SCI.git", "f6f88fd73cd614dbeee17d61a0dbde3678b7e183"),
    "egan": ("https://github.com/arsenyinfo/EnlightenGAN-inference.git", "6b68a71f0b973912cffad25bff243b28530de823"),
}
WEIGHTS = {
    "zdce": ("zdce/Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth",
             "ca8855b90df9a80fa4195a831f33d3476b1964f787eb70602797c773067f3b84"),
    "sci_easy": ("sci/CVPR/weights/easy.pt", "b17326a26a93bf187ecbab217f9d3c57467a8b56020d4d9ff600ba257bbffb36"),
    "sci_medium": ("sci/CVPR/weights/medium.pt", "4ff1e7e66e8f18114f790e5085ca4c936f0858e329e7ad1cb65b8aa09a9c6916"),
    "sci_difficult": ("sci/CVPR/weights/difficult.pt", "657fa1f280cae1035df0d5cbe628e91f2d0f28660df608a3fa3f7e9a71da5a13"),
    "egan": ("egan/enlighten_inference/enlighten.onnx",
             "4e9ba42dfda46dc2dd8285390ff3b0a1e0c739b506be8fd0505351d7e006cf2b"),
}


def fetch(name):
    """Clone a repo at its pinned commit (once) and return its folder."""
    url, commit = REPOS[name]
    path = os.path.join(THIRD, name)
    if not os.path.isdir(path):
        os.makedirs(THIRD, exist_ok=True)
        subprocess.run(["git", "clone", "-q", url, path], check=True)
        subprocess.run(["git", "-C", path, "checkout", "-q", commit], check=True)
    return path


def weight_path(key):
    rel, sha = WEIGHTS[key]
    fetch(rel.split("/")[0])
    path = os.path.join(THIRD, rel)
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if got != sha:
        raise RuntimeError(f"checksum mismatch for {rel}: {got}")
    return path


def _load_state(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return {k.replace("module.", "", 1): v for k, v in sd.items()}


def _to_tensor(img, device):
    return torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)


def _to_uint8(t):
    x = t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


# ---------------- Zero-DCE++ (copied from the official model.py) ----------------
class CSDN_Tem(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depth_conv = nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch)
        self.point_conv = nn.Conv2d(in_ch, out_ch, 1, 1, 0, groups=1)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class ZeroDCEpp(nn.Module):
    def __init__(self, scale_factor=12):
        super().__init__()
        self.scale_factor = scale_factor
        nf = 32
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = CSDN_Tem(3, nf)
        self.e_conv2 = CSDN_Tem(nf, nf)
        self.e_conv3 = CSDN_Tem(nf, nf)
        self.e_conv4 = CSDN_Tem(nf, nf)
        self.e_conv5 = CSDN_Tem(nf * 2, nf)
        self.e_conv6 = CSDN_Tem(nf * 2, nf)
        self.e_conv7 = CSDN_Tem(nf * 2, 3)

    def forward(self, x):
        H, W = x.shape[-2:]
        x_down = x if self.scale_factor == 1 else F.interpolate(x, scale_factor=1 / self.scale_factor, mode="bilinear")
        x1 = self.relu(self.e_conv1(x_down))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        if self.scale_factor != 1:   # official: UpsamplingBilinear2d (align_corners=True); we upsample to exact size
            x_r = F.interpolate(x_r, size=(H, W), mode="bilinear", align_corners=True)
        for _ in range(8):           # the 8 light-enhancement curve iterations
            x = x + x_r * (torch.pow(x, 2) - x)
        return x


# ---------------- SCI (copied from the official CVPR/model.py) ----------------
class SCIEnhance(nn.Module):
    def __init__(self, layers=1, channels=3):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, channels, 3, 1, 1), nn.ReLU())
        self.conv = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1), nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.ModuleList([self.conv for _ in range(layers)])
        self.out_conv = nn.Sequential(nn.Conv2d(channels, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, x):
        fea = self.in_conv(x)
        for conv in self.blocks:
            fea = fea + conv(fea)
        illu = torch.clamp(self.out_conv(fea) + x, 0.0001, 1)
        return illu


class SCI(nn.Module):
    def __init__(self):
        super().__init__()
        self.enhance = SCIEnhance()

    def forward(self, x):
        return torch.clamp(x / self.enhance(x), 0, 1)


class Enhancer:
    """Callable wrapper: enh(img_uint8) -> enhanced img_uint8."""

    def __init__(self, kind, device=None, sci_weight="medium", weight_file=None):
        """weight_file: use an already-downloaded weight file (offline demo); it must match the
        pinned SHA-256 in WEIGHTS. Default: fetch the pinned repo (needs internet the first time)."""
        self.kind = kind
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        key = {"Z": "zdce", "S": f"sci_{sci_weight}", "E": "egan"}[kind]
        wpath = weight_file if weight_file is not None else weight_path(key)
        if weight_file is not None:
            got = hashlib.sha256(open(weight_file, "rb").read()).hexdigest()
            if got != WEIGHTS[key][1]:
                raise RuntimeError(f"checksum mismatch for {weight_file}")
        if kind == "Z":
            self.net = ZeroDCEpp(12)
            self.net.load_state_dict(_load_state(wpath), strict=True)
        elif kind == "S":
            self.net = SCI()
            sd = _load_state(wpath)
            sd = {k: v for k, v in sd.items() if k.startswith("enhance.")}   # as Finetunemodel does
            missing, _ = self.net.load_state_dict(sd, strict=False)
            if missing:
                raise RuntimeError(f"SCI weights missing keys: {missing}")
        elif kind == "E":
            from onnxruntime import InferenceSession
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]
            # Note: in the Kaggle test run the CUDA provider failed on one conv layer (cuDNN frontend,
            # "OP not supported") and onnxruntime fell back to CPU for every image; CPU is used here
            # whenever no GPU is present. Input channel order is RGB (verified from the ONNX graph).
            self.sess = InferenceSession(wpath, providers=providers)
            self.net = None
        else:
            raise ValueError(kind)
        if self.net is not None:
            self.net.eval().to(self.device)
            for p in self.net.parameters():
                p.requires_grad_(False)
        print(f"[enhancer] {kind} loaded" + (f" (SCI weight: {sci_weight})" if kind == "S" else ""))

    @torch.inference_mode()
    def __call__(self, img):
        if self.kind == "E":
            return self._egan(img)
        return _to_uint8(self.net(_to_tensor(img, self.device)))

    def _egan(self, img):
        # identical to EnlightenOnnxModel.predict (pad to a multiple of 16, [0,1] in, [-1,1] out)
        h, w, _ = img.shape
        H, W = (h // 16 + 1) * 16, (w // 16 + 1) * 16
        x = np.pad(img, ((0, H - h), (0, W - w), (0, 0)), mode="constant")
        x = np.expand_dims(np.transpose(x, (2, 0, 1)).astype(np.float32) / 255.0, 0)
        out, = self.sess.run(["output"], {"input": x})
        out = (np.transpose(out[0], (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(out, 0, 255).astype(np.uint8)[:h, :w, :]
