#!/usr/bin/env bash
# Run the daily movers scan and upload only its JSON output to S3.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/Users/praveenjeendru/stockalert/stock-agent}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/bin/python}"
cd "$PROJECT_DIR"
"$PYTHON_BIN" movers.py
PROJECT_DIR="$PROJECT_DIR" ./upload_movers_s3.sh
