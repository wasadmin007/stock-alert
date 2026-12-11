#!/bin/zsh
# Run the daily movers scan and upload only its JSON output to S3.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/Users/praveenjeendru/stockalert/stock-agent}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/bin/python}"
S3_BUCKET="${S3_BUCKET:?Set S3_BUCKET to the destination bucket name.}"
S3_KEY="${S3_KEY:-movers.json}"
AWS_PROFILE="${AWS_PROFILE:-}"

if ! AWS_BIN="$(command -v aws)"; then
    print -u2 'AWS CLI was not found. Install it and ensure its directory is in PATH.'
    exit 1
fi

cd "$PROJECT_DIR"
"$PYTHON_BIN" movers.py
aws_profile_args=()
if [[ -n "$AWS_PROFILE" ]]; then
    aws_profile_args=(--profile "$AWS_PROFILE")
fi
"$AWS_BIN" "${aws_profile_args[@]}" s3api put-object \
    --bucket "$S3_BUCKET" \
    --key "$S3_KEY" \
    --body "$PROJECT_DIR/movers.json" \
    --content-type application/json
