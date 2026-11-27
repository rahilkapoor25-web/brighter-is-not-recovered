#!/bin/bash
# Reproduces every table and figure in the report.
# Usage: DATA_DIR=/path/to/LIS bash run_all.sh
set -e
DATA_DIR=${DATA_DIR:-data/LIS}
echo "Data: $DATA_DIR"
# Steps are added here as scripts are written:
#   1. prepare splits      2. sanity checks
#   3. run all arms        4. evaluate + bootstrap
#   5. figures and tables
