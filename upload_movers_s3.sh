#!/usr/bin/env bash
# Upload an existing movers.json file to S3. This script does not run the scan.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/Users/praveenjeendru/stockalert/stock-agent}"
S3_BUCKET="${S3_BUCKET:?Set S3_BUCKET to the destination bucket name.}"
S3_KEY="${S3_KEY:-movers.json}"
AWS_PROFILE="${AWS_PROFILE:-}"

if ! AWS_BIN="$(command -v aws)"; then
    echo 'AWS CLI was not found. Install it and ensure its directory is in PATH.' >&2
    exit 1
fi

MOVERS_FILE="$PROJECT_DIR/movers.json"
if [[ ! -f "$MOVERS_FILE" ]]; then
    echo "Movers data was not found: $MOVERS_FILE" >&2
    exit 1
fi

aws_profile_args=()
if [[ -n "$AWS_PROFILE" ]]; then
    aws_profile_args=(--profile "$AWS_PROFILE")
fi
"$AWS_BIN" "${aws_profile_args[@]}" s3api put-object \
    --bucket "$S3_BUCKET" \
    --key "$S3_KEY" \
    --body "$MOVERS_FILE" \
    --content-type application/json
