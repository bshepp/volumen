"""Patch /tmp/train_and_upload.sh to upload logs and preprocessed plans to S3."""
import os
import re
import time
import sys

TARGET = "/tmp/train_and_upload.sh"

# Wait for the file to be created by user-data
print("Waiting for train_and_upload.sh to be created...")
for i in range(360):  # up to 1 hour
    if os.path.exists(TARGET):
        break
    time.sleep(10)
else:
    print("ERROR: train_and_upload.sh never appeared after 1 hour")
    sys.exit(1)

print(f"Found {TARGET}, patching upload function...")

with open(TARGET, "r") as f:
    content = f.read()

NEW_FUNC = r'''upload_checkpoint() {
    echo "=== Uploading to S3 at $(date) ==="

    # Model checkpoints + plans
    aws s3 sync "${MODEL_DIR}/" "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/model/" \
        --region us-east-1 \
        --exclude "*.npz" \
        --exclude "debug.json"

    # Preprocessed plans (needed for inference without re-preprocessing)
    PREPROCESSED_PLANS="${nnUNet_preprocessed}/${DATASET_NAME}"
    if [ -d "${PREPROCESSED_PLANS}" ]; then
        aws s3 sync "${PREPROCESSED_PLANS}/" "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/preprocessed_plans/" \
            --region us-east-1 \
            --exclude "*.npz" \
            --exclude "*.npy"
    fi

    # Training log
    if [ -f "/home/ubuntu/vesuvius/nnunet_training.log" ]; then
        aws s3 cp "/home/ubuntu/vesuvius/nnunet_training.log" \
            "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/nnunet_training.log" \
            --region us-east-1
    fi

    # Setup log
    if [ -f "/var/log/vesuvius-setup.log" ]; then
        aws s3 cp "/var/log/vesuvius-setup.log" \
            "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/vesuvius-setup.log" \
            --region us-east-1
    fi

    echo "=== Upload complete ==="
}'''

old_pattern = r'upload_checkpoint\(\) \{[^}]+?\}'
patched = re.sub(old_pattern, NEW_FUNC, content, count=1)

if patched == content:
    print("WARNING: Pattern not matched, appending override instead")
    patched = content.replace(
        "# Start training",
        NEW_FUNC + "\n\n# Start training",
    )

with open(TARGET, "w") as f:
    f.write(patched)

print("Successfully patched upload_checkpoint function")
