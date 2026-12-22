#!/usr/bin/env bash
# Upload an existing research_candidates.json file to S3. This does not run the scan.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
S3_BUCKET="${S3_BUCKET:?Set S3_BUCKET to the destination bucket name.}"
S3_KEY="${S3_KEY:-research_candidates.json}"
AWS_PROFILE="${AWS_PROFILE:-}"

if ! AWS_BIN="$(command -v aws)"; then
    echo 'AWS CLI was not found. Install it and ensure its directory is in PATH.' >&2
    exit 1
fi

RESEARCH_FILE="$PROJECT_DIR/research_candidates.json"
if [[ ! -f "$RESEARCH_FILE" ]]; then
    echo "Research data was not found: $RESEARCH_FILE" >&2
    exit 1
fi

aws_profile_args=()
if [[ -n "$AWS_PROFILE" ]]; then
    aws_profile_args=(--profile "$AWS_PROFILE")
fi
"$AWS_BIN" "${aws_profile_args[@]}" s3api put-object \
    --bucket "$S3_BUCKET" \
    --key "$S3_KEY" \
    --body "$RESEARCH_FILE" \
    --content-type application/json \
    --cache-control no-cache
