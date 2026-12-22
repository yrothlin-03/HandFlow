# Written for HandFlow (no upstream source): mean ± std over seeds of the YAML files
# written by handmdm_eval.py, printed next to the HandMDM paper's Table 2.
#   python handmdm_eval_aggregate.py --split test_unseen
# std is numpy's default (population, ddof=0); the paper does not say which one it uses.
import argparse
from pathlib import Path

import numpy as np
import yaml

from handmdm_inference import DEFAULT_RUN_DIR

# Table 2, row LLM(Phonology+HMS), right sub-column (test texts with phonology + HMS)
PAPER = {
    "test_unseen": {"m2m/R01": "17.53 ± 2.2", "m2m/R03": "36.20 ± 2.6", "FID": "0.40"},
    "test_seen": {"m2m/R01": "21.68 ± 0.3", "m2m/R03": "34.18 ± 0.6", "FID": "0.16"},
}
KEYS = ["m2m/R01", "m2m/R02", "m2m/R03", "m2m/R05", "m2m/R10",
        "m2t/R01", "m2t/R02", "m2t/R03", "m2t/R05", "m2t/R10", "FID", "gt_FID_halves"]


def read_metrics(path):
    # The YAML is followed by a LaTeX row (save_metric): keep the part before the blank line
    text = path.read_text().split("\n\n")[0]
    return yaml.safe_load(text)


parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
parser.add_argument("--dataset", default="bobsl3dt_test_manually_cleaned_phon_ms")
parser.add_argument("--split", default="test_unseen")
parser.add_argument("--guidance", type=float, default=15.0)
parser.add_argument("--noise", choices=["variance", "std"], default="variance", help="see handmdm_eval.py")
args = parser.parse_args()

folder = args.run_dir / "metrics" / args.dataset / args.split
files = sorted(folder.glob(f"guidance{args.guidance}_epoch*/metrics_thmr_epoch*_seed*.yaml"))
files = [f for f in files if f.parent.name.endswith("_std") == (args.noise == "std")]
assert files, f"no metrics file in {folder}"
runs = {f.stem.split("_seed")[-1]: read_metrics(f) for f in files}
print(f"{args.dataset}/{args.split} | noise {args.noise} | guidance {args.guidance} | {len(runs)} seeds: {', '.join(runs)}\n")

paper = PAPER.get(args.split, {})
print(f"{'metric':<15}{'ours (mean ± std)':<22}{'paper':<15}per seed")
for key in KEYS:
    values = np.array([r[key] for r in runs.values() if key in r], dtype=float)
    if len(values) == 0:
        continue
    print(f"{key:<15}{f'{values.mean():.2f} ± {values.std():.2f}':<22}{paper.get(key, ''):<15}"
          + "  ".join(f"{v:.2f}" for v in values))
