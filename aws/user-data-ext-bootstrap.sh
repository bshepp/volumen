#!/bin/bash
set -ex
exec > /var/log/vesuvius-bootstrap.log 2>&1
echo "=== Bootstrap started at $(date) ==="
S3_BUCKET="vesuvius-challenge-training-290318"
aws s3 cp "s3://${S3_BUCKET}/code/aws/user-data-ext-training.sh" /tmp/setup.sh --region us-east-1
chmod +x /tmp/setup.sh
bash /tmp/setup.sh
