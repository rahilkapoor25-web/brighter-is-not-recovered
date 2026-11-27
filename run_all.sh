#!/bin/bash
# Reproduces every table and figure in the report from a fresh clone.
# Usage: DATA_DIR=/path/to/LIS bash run_all.sh
#   (download LIS first: python -m src.download_data --out /path/to/LIS)
set -eo pipefail
DATA_DIR=${DATA_DIR:-data/LIS}
LOG=results/logs
mkdir -p $LOG
echo "Data: $DATA_DIR"

# 0. environment (package versions, GPU) for the README
python -c "import sys,torch,torchvision,numpy;print('python',sys.version.split()[0],'torch',torch.__version__,'torchvision',torchvision.__version__,'numpy',numpy.__version__,'gpu',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" | tee $LOG/00_env.log

# 1. clean ground-truth files for test and dev
python -m src.data --data_dir "$DATA_DIR" | tee $LOG/01_data.log

# 2. sanity checks on dev images
python -m src.sanity_checks --data_dir "$DATA_DIR" | tee $LOG/02_sanity.log

# 3. detector on every arm (test split)
python -m src.run_arms --data_dir "$DATA_DIR" --split test --arms A N | tee $LOG/03_run_test.log

# 4. box AP, dAP, GC
python -m src.evaluate --split test | tee $LOG/04_eval_test.log
