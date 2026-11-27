"""The frozen detector: torchvision Mask R-CNN R50-FPN with COCO weights.

Weights are never updated (eval mode, requires_grad=False). We only use its boxes,
so the mask branch is switched off to save time; this does not change the boxes.
Only the 8 LIS classes are kept; the other 72 COCO classes are discarded.
"""
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights

from src.data import COCO_TO_OURS


def build_detector(device=None, pretrained=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    model = maskrcnn_resnet50_fpn(weights=weights, weights_backbone=None)
    # boxes only: skip the mask head (RoIHeads.has_mask() becomes False)
    model.roi_heads.mask_roi_pool = None
    model.roi_heads.mask_head = None
    model.roi_heads.mask_predictor = None
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[detector] Mask R-CNN R50-FPN, COCO_V1 weights={pretrained}, frozen, device={device}")
    return model, device


@torch.inference_mode()
def detect(model, device, img_uint8, image_id):
    """Run the detector on one HxWx3 uint8 RGB image; return COCO-format detections."""
    x = torch.from_numpy(np.array(img_uint8, copy=True)).permute(2, 0, 1).float().div(255).to(device)
    out = model([x])[0]
    boxes = out["boxes"].cpu().numpy()
    scores = out["scores"].cpu().numpy()
    labels = out["labels"].cpu().numpy()
    dets = []
    for (x1, y1, x2, y2), s, l in zip(boxes, scores, labels):
        cat = COCO_TO_OURS.get(int(l))
        if cat is None:
            continue
        dets.append({"image_id": image_id, "category_id": cat,
                     "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                     "score": float(s)})
    return dets
