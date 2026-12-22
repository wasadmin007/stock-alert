#!/usr/bin/env bash
# Build the independent market-research JSON file and upload it to S3.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$PROJECT_DIR"
"$PYTHON_BIN" research_candidates.py "$@"
PROJECT_DIR="$PROJECT_DIR" bash ./upload_research_candidates_s3.sh
