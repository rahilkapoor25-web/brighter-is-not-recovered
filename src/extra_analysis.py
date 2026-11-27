"""Exploratory follow-ups (NOT pre-registered; reported as such in the report).

Computed only from committed outputs (bootstrap samples and per-image input logs):
  * paired contrasts: each enhancer vs the dev-tuned global gamma G, E1 vs Z, SCI weight pairs
  * mean sRGB luma of every arm's input, and the per-image gammas used by the matched arms
    (explains why matched gamma can score below G: it copies the enhancers' much higher brightness)

Usage:  python -m src.extra_analysis
Output: results/tables/test_extra_contrasts.csv, results/tables/test_input_brightness.csv
"""
import csv, os
import numpy as np

from src.common import RESULTS

PAIRS = [("Z", "G"), ("S", "G"), ("E", "G"), ("E1", "Z"),
         ("S_difficult", "S_medium"), ("S_medium", "S_easy"), ("G", "M_Z"), ("G", "M_S"), ("G", "M_E")]
ARMS = ["A", "N", "G", "Z", "S", "E", "M_Z", "M_S", "M_E", "E1"]


def read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def main():
    T = os.path.join(RESULTS, "tables")
    full = {r["arm"]: float(r["box_AP"]) for r in read(os.path.join(T, "test_main_table.csv")) if r["arm"] in ARMS or r["arm"].startswith("S_")}
    samples = read(os.path.join(T, "test_bootstrap_samples.csv"))
    S = {k: np.array([float(r[k]) for r in samples]) for k in samples[0]}
    rows = []
    for a, b in PAIRS:
        if a in S and b in S:
            d = S[a] - S[b]
            rows.append({"contrast": f"{a} - {b}", "dAP": round(full[a] - full[b], 2),
                         "lo95": round(float(np.percentile(d, 2.5)), 2), "hi95": round(float(np.percentile(d, 97.5)), 2)})
            print(rows[-1])
    with open(os.path.join(T, "test_extra_contrasts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    out = []
    for a in ARMS:
        log = read(os.path.join(RESULTS, "logs", f"test_{a}_inputs.csv"))
        if not log:
            continue
        luma = np.array([float(r["mean_luma"]) for r in log])
        row = {"arm": a, "mean_luma": round(float(luma.mean()), 4), "median_luma": round(float(np.median(luma)), 4)}
        if "gamma" in log[0]:
            g = np.array([float(r["gamma"]) for r in log])
            row.update(median_gamma=round(float(np.median(g)), 3),
                       unreachable=sum(r["match_reached"] == "False" for r in log))
        out.append(row)
        print(row)
    keys = []
    for r in out:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(T, "test_input_brightness.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
    print("[extra] saved test_extra_contrasts.csv and test_input_brightness.csv")


if __name__ == "__main__":
    main()
