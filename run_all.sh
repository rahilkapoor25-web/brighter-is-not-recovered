#!/bin/bash
# Reproduces every table and figure in the report from a fresh clone.
#   python -m src.download_data --out /path/to/LIS      (once, ~4.3 GB)
#   DATA_DIR=/path/to/LIS bash run_all.sh
# Settings in configs/settings.yaml were chosen on the dev split (src/tune_on_dev.py, run by
# `bash run_all.sh tune`) and frozen at git tag `protocol-frozen` before the single test run.
set -eo pipefail
DATA_DIR=${DATA_DIR:-data/LIS}
LOG=results/logs
mkdir -p $LOG
echo "Data: $DATA_DIR"
ENH_ARMS="Z S E"
MATCHED="M_Z M_S M_E"
ABLATION="S_easy S_medium S_difficult"
EXT="E1"

# 0. environment (package versions, GPU)
python -c "import sys,torch,torchvision,numpy;print('python',sys.version.split()[0],'torch',torch.__version__,'torchvision',torchvision.__version__,'numpy',numpy.__version__,'gpu',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" | tee $LOG/00_env.log

# 1. clean ground-truth files for test (604 pairs) and dev (300 train pairs)
python -m src.data --data_dir "$DATA_DIR" | tee $LOG/01_data.log

# 2. sanity checks on dev images
python -m src.sanity_checks --data_dir "$DATA_DIR" | tee $LOG/02_sanity.log

if [ "$1" == "tune" ]; then
  # dev only: every candidate setting, then pick the best and write configs/settings.yaml
  python -m src.run_arms --data_dir "$DATA_DIR" --split dev --arms A N \
      gamma_0.2 gamma_0.3 gamma_0.4 gamma_0.5 gamma_0.6 gamma_0.7 gamma_0.8 gamma_0.9 \
      S_easy S_medium S_difficult E1_h3 E1_h5 E1_h10 | tee $LOG/03_dev_runs.log
  python -m src.tune_on_dev | tee $LOG/04_dev_tuning.log
  exit 0
fi

# 3. single test run: every arm through the frozen detector
python -m src.run_arms --data_dir "$DATA_DIR" --split test \
    --arms A N G $ENH_ARMS $MATCHED $ABLATION $EXT | tee $LOG/05_test_runs.log

# 4. main table: AP, gap, dAP, GC, L(m) with paired-bootstrap intervals
python -m src.evaluate --split test | tee $LOG/06_test_ap.log
python -m src.bootstrap --arms A N G $ENH_ARMS $MATCHED $ABLATION $EXT | tee $LOG/07_bootstrap.log

# 4b. exploratory follow-ups (not pre-registered): enhancers vs tuned gamma, input brightness
python -m src.extra_analysis | tee $LOG/07b_extra.log

# 5. object-level counts (recovered / lost / dFP) vs the dark input
python -m src.objects counts --arms G $ENH_ARMS $MATCHED $EXT | tee $LOG/08_objects.log

# 6. extension: results by darkness level (LIS exposure-ratio subsets)
python -m src.slices --data_dir "$DATA_DIR" --arms A N G $ENH_ARMS $EXT | tee $LOG/09_slices.log

# 7. figures
python -m src.figures --data_dir "$DATA_DIR" | tee $LOG/10_figures.log
echo "Done. Tables: results/tables  Figures: results/figures  Logs: results/logs"
