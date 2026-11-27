# Brighter Is Not Recovered
UCS532 Computer Vision — Problem P05: Low-light enhancement with a downstream test

## Problem
How much of a frozen COCO-pretrained Mask R-CNN's dark-to-normal detection gap do
off-the-shelf low-light enhancers (Zero-DCE++, SCI, EnlightenGAN) close on real
paired images, and is any gain more than a brightness-matched gamma curve gives?

## Dataset
LIS (Low-light Instance Segmentation) — https://huggingface.co/datasets/Linwei-Chen/LIS (CC BY 4.0)
- Used: `RGB_Dark` + `RGB_Normal` images and the COCO-format annotations.
- Test: the released test split (privacy-filtered by the authors: 604 images, not the 669 in the paper).
- Dev: a fixed-seed subset of the train split, used only to choose settings.
- The dataset is **not** stored in this repo. Download:
  ```python
  from huggingface_hub import snapshot_download
  snapshot_download("Linwei-Chen/LIS", repo_type="dataset", local_dir="data/LIS",
                    allow_patterns=["RGB_Normal/*", "RGB_Dark/*", "annotations/*"])
  ```

## Setup
```bash
pip install -r requirements.txt
```

## Reproduce the main table
```bash
DATA_DIR=data/LIS bash run_all.sh
```

## Hardware and runtime
Kaggle notebook, GPU: ___ , total runtime: ___

## Results
_(table goes here)_

## Credits
- LIS dataset: L. Chen, Y. Fu, K. Wei, D. Zheng, F. Heide, "Instance Segmentation in the Dark", IJCV 2023 — https://github.com/Linwei-Chen/LIS
- Mask R-CNN R50-FPN COCO weights: torchvision
- Zero-DCE++: C. Li, C. Guo, C. C. Loy (TPAMI 2022) — link + licence: ___
- SCI: L. Ma et al. (CVPR 2022) — link + licence: ___
- EnlightenGAN: Y. Jiang et al. (TIP 2021) — link + licence: ___

## AI declaration
Claude (Anthropic) was used for: repository setup; ___ (complete before submission).
