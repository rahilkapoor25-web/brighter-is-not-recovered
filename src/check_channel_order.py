"""Verify input formats and RGB/BGR handling (documentation check; changes nothing).

1. EnlightenGAN ONNX: reads the graph. The first layer is a per-channel 2x-1 rescale (no channel
   permutation) and the built-in grey attention map weights channels 0/1/2 by 0.299/0.587/0.114,
   i.e. the model expects RGB. (The wrapper's README example uses OpenCV BGR; the original
   EnlightenGAN code loads images with PIL as RGB.)
2. Optionally, with demo assets present: file formats of the dark/normal samples, and EnlightenGAN
   output colour vs the normal image when fed RGB vs BGR.
Usage:  python -m src.check_channel_order [--onnx path] [--samples demo/assets]
"""
import argparse, json, os
import numpy as np


def onnx_check(path):
    import onnx
    from onnx import numpy_helper
    g = onnx.load(path).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    first = g.node[0]
    w = init[first.input[1]].reshape(-1); b = init[first.input[2]].reshape(-1)
    consts = [float(numpy_helper.to_array(n.attribute[0].t)) for n in g.node
              if n.op_type == "Constant" and numpy_helper.to_array(n.attribute[0].t).size == 1]
    luma = [c for c in consts if round(c, 3) in (0.299, 0.587, 0.114)]
    print(f"[egan] first op {first.op_type}, weight shape {init[first.input[1]].shape}: scale {w.tolist()} bias {b.tolist()}")
    print(f"[egan] grey-map weights in channel order 0,1,2: {[round(c, 3) for c in luma]}")
    ok = init[first.input[1]].shape[1] == 1 and [round(c, 3) for c in luma[:3]] == [0.299, 0.587, 0.114]
    print(f"[egan] {'RGB expected (channel 0 = R): pipeline feeds RGB -> correct' if ok else 'UNEXPECTED graph: check manually'}")


def sample_check(assets, onnx_path):
    from PIL import Image
    from onnxruntime import InferenceSession
    samples = json.load(open(os.path.join(assets, "samples.json")))
    sess = InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    def egan(x):
        h, w, _ = x.shape; H, W = (h // 16 + 1) * 16, (w // 16 + 1) * 16
        t = np.pad(x, ((0, H - h), (0, W - w), (0, 0)))[None].transpose(0, 3, 1, 2).astype(np.float32) / 255
        out, = sess.run(["output"], {"input": t})
        return np.clip((out[0].transpose(1, 2, 0) + 1) / 2 * 255, 0, 255)[:h, :w]

    for s in samples:
        for kind in ("dark", "normal"):
            im = Image.open(os.path.join(assets, s[kind]))
            print(f"[format] {s['name']} {kind}: {os.path.splitext(s[kind])[1]} {im.format} mode={im.mode} size={im.size}")
        dark = np.asarray(Image.open(os.path.join(assets, s["dark"])).convert("RGB"))
        normal = np.asarray(Image.open(os.path.join(assets, s["normal"])).convert("RGB")).astype(float)
        rgb = egan(dark)
        bgr = egan(dark[..., ::-1])[..., ::-1]

        def chroma_err(y):   # compare colour balance (channel share of total), not brightness
            c = y.reshape(-1, 3).mean(0); n = normal.reshape(-1, 3).mean(0)
            return float(np.abs(c / c.sum() - n / n.sum()).sum())
        print(f"[egan] {s['name']}: colour-balance error vs normal  RGB-fed {chroma_err(rgb):.4f}  BGR-fed {chroma_err(bgr):.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default=None)
    p.add_argument("--samples", default=None)
    a = p.parse_args()
    if a.onnx is None and a.samples:
        a.onnx = os.path.join(a.samples, json.load(open(os.path.join(a.samples, "manifest.json")))["egan"])
    onnx_check(a.onnx)
    if a.samples:
        sample_check(a.samples, a.onnx)
