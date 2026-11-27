"""Choose every tunable setting on the DEV split only, then write them into configs/settings.yaml.

  global gamma (arm G)   best dev box AP among GAMMAS
  SCI weight file        best dev box AP among easy / medium / difficult
  NLM strength (E1)      best dev box AP among NLM_H
  tau                    max F1 on dark dev images (src.objects.choose_tau)

Run AFTER:  python -m src.run_arms --split dev --arms A N <all candidate arms>
After this, commit and `git tag protocol-frozen` BEFORE the single test run.
Usage:  python -m src.tune_on_dev
"""
import csv, json, os, re

from src.common import ROOT, RESULTS, WORK
from src.evaluate import load_gt, box_ap
from src.objects import choose_tau

GAMMAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SCI_WEIGHTS = ["easy", "medium", "difficult"]
NLM_H = [3, 5, 10]
CANDIDATES = [f"gamma_{g}" for g in GAMMAS] + [f"S_{w}" for w in SCI_WEIGHTS] + [f"E1_h{h}" for h in NLM_H]


def main():
    coco = load_gt(os.path.join(WORK, "dev_gt.json"))
    ap = {}
    for a in ["A", "N"] + CANDIDATES:
        f = os.path.join(RESULTS, "detections", "dev", f"{a}.json")
        ap[a] = box_ap(coco, json.load(open(f)))[0]
        print(f"[dev] {a:<14} box AP {ap[a]:.2f}")
    best_g = max(GAMMAS, key=lambda g: ap[f"gamma_{g}"])
    best_w = max(SCI_WEIGHTS, key=lambda w: ap[f"S_{w}"])
    best_h = max(NLM_H, key=lambda h: ap[f"E1_h{h}"])
    tau = choose_tau("dev")
    with open(os.path.join(RESULTS, "tables", "dev_tuning.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["arm", "dev_box_AP"])
        for a, v in ap.items():
            w.writerow([a, round(v, 2)])

    path = os.path.join(ROOT, "configs", "settings.yaml")
    s = open(path).read()
    s = re.sub(r"global_gamma: .*", f"global_gamma: {best_g}", s)
    s = re.sub(r"sci_weight: .*", f"sci_weight: {best_w}", s)
    s = re.sub(r"score_threshold_tau: .*", f"score_threshold_tau: {tau}", s)
    s = re.sub(r"nlm_h: .*", f"nlm_h: {best_h}", s)
    open(path, "w").write(s)
    print(f"[dev] chosen: global_gamma={best_g}  sci_weight={best_w}  nlm_h={best_h}  tau={tau}  -> {path}")


if __name__ == "__main__":
    main()
