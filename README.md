# Brighter Is Not Recovered
**UCS532 Computer Vision — Open Challenge, Problem P05 (low-light enhancement with a downstream test)**
Rahil Kapoor (1024170352)

## Problem
How much of a frozen COCO-pretrained Mask R-CNN's dark→normal detection gap do three public low-light enhancers
(Zero-DCE++, SCI, EnlightenGAN) close on real, pixel-aligned image pairs, and is any gain more than a gamma curve
matched to the same mean brightness gives? Nothing is trained: only the input image changes.

## Results (LIS released test split, 604 pairs; paired bootstrap B=1000, seed 42)
| Arm | box AP [95% CI] | ΔAP vs dark | Gap closure GC [95% CI] | L(m) vs matched γ [98.3% CI] |
|---|---|---|---|---|
| Dark (A) | 24.43 [22.40, 27.59] | – | – | – |
| Normal (N) | 48.45 [46.70, 50.99] | +24.02 | 1 | – |
| Global γ = 0.7 (G) | 29.74 | +5.31 | 0.221 [0.189, 0.260] | – |
| Zero-DCE++ (Z) | 31.93 | +7.51 | 0.312 [0.269, 0.364] | +6.50 [5.29, 7.77] |
| SCI, medium (S) | 32.15 | +7.72 | 0.322 [0.283, 0.365] | +4.93 [3.52, 6.18] |
| EnlightenGAN (E) | 30.48 | +6.05 | 0.252 [0.208, 0.301] | +8.45 [6.95, 10.04] |
| Z + NL-means (E1, extension) | 31.38 | +6.96 | 0.290 [0.244, 0.338] | – |

Gap AP(N) − AP(A) = 24.02 [21.34, 26.09]. Pre-declared hypotheses: **H1 not supported, H2 not supported, H3 supported**.
Caveat on H2: matched gamma equalises only *mean* luminance with one global curve and turned out to be a weak control
(it scores below the tuned global γ). Against that tuned γ the enhancers' edge is small: Zero-DCE++ +2.19 [1.31, 3.00],
SCI +2.41 [1.64, 3.06], EnlightenGAN +0.74 [−0.17, 1.51] (exploratory, `results/tables/test_extra_contrasts.csv`)
(see the report's "Changes from the proposal"). Full tables: `results/tables/`. Every number traces to `results/logs/`.

## Dataset
LIS (Low-light Instance Segmentation), Chen et al., IJCV 2023 — https://huggingface.co/datasets/Linwei-Chen/LIS (CC BY 4.0).
- Used: `RGB_Dark` + `RGB_Normal` (1200×800) and `annotations/lis_coco_png_*` (0-based ids, class order per the LIS README).
- Test: `lis_coco_png_test+1.json` — 604 pairs, 2,680 boxes (the public release removed 65 test scenes for privacy).
- Dev (all tuning): fixed-seed 300-pair subset of `lis_coco_png_train.json`.
- Not stored here. Download (≈4.3 GB):
  ```bash
  python -m src.download_data --out data/LIS
  ```

## Setup
```bash
pip install -r requirements.txt        # use onnxruntime instead of onnxruntime-gpu on CPU-only machines
```

## Reproduce everything (one command)
```bash
DATA_DIR=data/LIS bash run_all.sh       # main table, object counts, slices, figures
DATA_DIR=data/LIS bash run_all.sh tune  # (optional) re-derive the dev-chosen settings in configs/settings.yaml
```
`kaggle_run.ipynb` runs both from a fresh clone of the `protocol-frozen` commit; that is exactly how the committed results were made.

## Offline viva demo (laptop, no internet)
Loads a dark LIS test image, applies gamma / Zero-DCE++ / SCI / EnlightenGAN (and matched gamma, if asked), runs the frozen
Mask R-CNN on CPU and draws the boxes next to the normal-light reference. Same models and weights as the experiments.

**Requirements:** Windows, macOS or Linux; Python 3.10+ (tested with 3.13); ~1 GB free disk (≈220 MB of assets + packages); 8 GB RAM; no GPU needed
(measured: about 40 s per sample for 6 panels on a 4-core CPU; EnlightenGAN is the slowest step).

**One-time setup (internet needed once):**
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r demo/requirements-demo.txt
python demo/setup_demo.py          # downloads weights + 3 sample pairs into demo/assets/, SHA-256 checked
```
**At the viva (offline):**
```bash
python demo/run_demo.py                     # sample 1: Dark | Global gamma | Zero-DCE++ | SCI | EnlightenGAN | Normal
python demo/run_demo.py --sample 2          # samples 1-3 = the images in results/figures/fig_examples.jpg
python demo/run_demo.py --arms A Z M_Z N    # dark, Zero-DCE++, its brightness-matched gamma, normal
python demo/run_demo.py --image my_dark.jpg # any dark photo of your own
```
`run_demo.py` blocks all network sockets before loading anything and verifies every asset's SHA-256, so it cannot silently
download. Output: a window plus `demo/output/<sample>.png`; the terminal prints brightness, box count and objects found per arm.
`src/check_channel_order.py` documents the RGB/BGR check (all models receive RGB).

## Hardware and runtime
Kaggle notebook, 1× NVIDIA Tesla T4 (16 GB), Python 3.13, torch 2.11.0, torchvision 0.26.0, onnxruntime-gpu 1.32.0.
EnlightenGAN note: onnxruntime's CUDA provider failed on one convolution (cuDNN frontend "OP not supported") on the first
test image and onnxruntime fell back to its CPU provider for **all** EnlightenGAN images. This affected run time only
(same network, weights and float32 arithmetic); the experiment needs an NVIDIA GPU only for speed.
Full run 2 h 04 min (Kaggle version log: "Successfully ran in 7434.3s"): download 3 min, dev tuning 36 min, test inference 73 min, bootstrap/objects/slices/figures 10 min.

## Protocol and seeds
- All settings (γ = 0.7, SCI weight = medium, τ = 0.6, NL-means h = 3) were chosen on dev only (`results/logs/04_dev_tuning.log`)
  and frozen at commit `3f262ba` (branch `protocol-frozen`) before the single test run.
- Seed 42 everywhere (`configs/settings.yaml`), printed as `[seed] 42` in every log.
- Sanity checks (`results/logs/02_sanity.log`): identity/γ=1 reproduce dark AP exactly, PNG lossless, shuffled labels → AP 0.25,
  GT-as-detections → AP 100, bootstrap reproduces pycocotools AP exactly.

## Repository
```
run_all.sh  kaggle_run.ipynb  configs/settings.yaml
src/  data.py detector.py enhancers.py arms.py run_arms.py evaluate.py bootstrap.py objects.py
      slices.py extra_analysis.py tune_on_dev.py sanity_checks.py figures.py report_numbers.py
results/  tables/ figures/ logs/   (per-detection JSONs are not committed: 25 MB, regenerated by run_all.sh)
report/  CVPR-format LaTeX source + main.pdf (numbers generated from results/tables)
slides/  UCS532_P05_slides.pptx + generator (numbers read from results/tables)
demo/    setup_demo.py (one-time, online) + run_demo.py (offline viva demo) + kaggle_demo_test.ipynb (the test run)
```
Implemented here: pairing and label cleaning, all arms, brightness matching, bootstrap (re-uses pycocotools' per-image
matching, verified identical to full re-evaluation), object matching, sanity checks, slices, figures.
Reused: detector, enhancer networks/weights, pycocotools, OpenCV (see Credits).

## Known limitations
- Matched gamma is a limited brightness control: it matches mean luminance only, not local contrast, noise or colour (see caveat above).
- Object counts (H3) use one score threshold, τ = 0.6, chosen on dark dev images; no threshold-sensitivity analysis was run.
- Dark inputs are camera JPEGs, normal references are PNGs, so part of the gap may be compression rather than darkness.
- E1 extension: OpenCV NL-means assumes BGR and was given RGB, so its internal luminance/colour split used swapped R/B weights (output channel order unaffected; only E1 is affected).
- One frozen detector, 8 classes, sRGB only; the public test set is 604 of the paper's 669 pairs.
- Per-detection JSONs are not committed; `run_all.sh` regenerates them.

## Credits (reused code, weights and data)
- **LIS dataset** — L. Chen, Y. Fu, K. Wei, D. Zheng, F. Heide, "Instance Segmentation in the Dark", IJCV 2023. https://github.com/Linwei-Chen/LIS (CC BY 4.0)
- **Mask R-CNN R50-FPN COCO weights** — torchvision (BSD-3-Clause). https://github.com/pytorch/vision
- **Zero-DCE++** — C. Li, C. Guo, C. C. Loy, TPAMI 2022. https://github.com/Li-Chongyi/Zero-DCE_extension (commit 09f202b; weights `Epoch99.pth`; non-commercial research licence). Network copied into `src/enhancers.py`.
- **SCI** — L. Ma et al., CVPR 2022. https://github.com/vis-opt-group/SCI (commit f6f88fd; weights `easy/medium/difficult.pt`). Network copied into `src/enhancers.py`.
- **EnlightenGAN** — Y. Jiang et al., TIP 2021. https://github.com/VITA-Group/EnlightenGAN; ONNX conversion of the released generator from https://github.com/arsenyinfo/EnlightenGAN-inference (MIT, commit 6b68a71).
- **pycocotools** (COCO API, BSD-2-Clause), **OpenCV** NL-means (Apache-2.0), **CVPR author kit** (report template).
- Weight files are fetched at pinned commits and checked by SHA-256 (`src/enhancers.py`); none are stored in this repo.

## Contribution and AI declaration
**Rahil Kapoor (1024170352)** chose the project and submitted the research proposal (18 Oct, prepared with AI assistance) that fixed
the research question, hypotheses, arms, metrics and analysis plan; set up and supervised the Kaggle and GitHub accounts the work ran on;
directed the work, requested an independent critical review and decided which corrections to apply; and presents the project.
He did not write the code or run the experiments himself.

**Claude (Anthropic, AI assistant)** helped draft the proposal; wrote the code in this repository (including the offline demo);
debugged it; ran the experiments on Kaggle through Rahil's account; and drafted the report, slides and this README from the generated
result tables. All numbers come from logs produced by `run_all.sh`; no result was edited by hand.
