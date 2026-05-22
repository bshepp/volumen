#!/bin/bash
set -ex
exec > /var/log/vesuvius-setup.log 2>&1
echo "=== Vesuvius nnU-Net training setup started at $(date) ==="

S3_BUCKET="vesuvius-challenge-training-290318"
WORK_DIR="/home/ubuntu/vesuvius"
DATA_DIR="${WORK_DIR}/data/vesuvius-challenge-surface-detection"
CODE_DIR="${WORK_DIR}/code"
OUTPUT_S3_PREFIX="outputs_nnunet"

NNUNET_BASE="${WORK_DIR}/nnunet_work"
export nnUNet_raw="${NNUNET_BASE}/nnUNet_raw"
export nnUNet_preprocessed="${NNUNET_BASE}/nnUNet_preprocessed"
export nnUNet_results="${NNUNET_BASE}/nnUNet_results"

DATASET_ID=11
DATASET_NAME="Dataset011_Vesuvius"
NUM_EPOCHS=200

sleep 10

mkdir -p "${WORK_DIR}" "${NNUNET_BASE}" "${nnUNet_raw}" "${nnUNet_preprocessed}" "${nnUNet_results}"
chown -R ubuntu:ubuntu "${WORK_DIR}"

echo "=== Adding swap space ==="
fallocate -l 8G /swapfile
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile

echo "=== Downloading code from S3 ==="
aws s3 sync "s3://${S3_BUCKET}/code/" "${CODE_DIR}/" --region us-east-1

echo "=== Downloading data from S3 ==="
mkdir -p "${DATA_DIR}"
aws s3 sync "s3://${S3_BUCKET}/data/vesuvius-challenge-surface-detection/" "${DATA_DIR}/" --region us-east-1

echo "=== Data download complete ==="
ls -la "${DATA_DIR}/"
df -h /

echo "=== Setting up Python ==="
cd "${CODE_DIR}"
ln -sf /usr/bin/python3 /usr/bin/python 2>/dev/null || true
pip install --upgrade pip
pip install nnunetv2 tifffile imagecodecs

echo "=== GPU Status ==="
nvidia-smi
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"

echo "=== Registering nnUNetTrainer_${NUM_EPOCHS}epochs ==="
python3 -c "
import os, nnunetv2
trainer_dir = os.path.join(
    os.path.dirname(nnunetv2.__path__[0]),
    'nnunetv2', 'training', 'nnUNetTrainer', 'variants', 'training_length',
)
os.makedirs(trainer_dir, exist_ok=True)
trainer_path = os.path.join(trainer_dir, 'nnUNetTrainer_${NUM_EPOCHS}epochs.py')
with open(trainer_path, 'w') as f:
    f.write('''import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class nnUNetTrainer_${NUM_EPOCHS}epochs(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device(\"cuda\")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = ${NUM_EPOCHS}
''')
print(f'Registered trainer at {trainer_path}')
"

echo "=== Step 1: Converting data to nnU-Net format ==="
chown -R ubuntu:ubuntu "${WORK_DIR}"
su - ubuntu -c "
    export nnUNet_raw='${nnUNet_raw}'
    export nnUNet_preprocessed='${nnUNet_preprocessed}'
    export nnUNet_results='${nnUNet_results}'
    cd ${CODE_DIR}
    python3 -m src_nnunet.convert_dataset \
        --data-dir ${DATA_DIR} \
        --output-dir ${nnUNet_raw}/${DATASET_NAME} \
        --spacing 7.91
"

echo "=== Step 2: Planning and preprocessing ==="
su - ubuntu -c "
    export nnUNet_raw='${nnUNet_raw}'
    export nnUNet_preprocessed='${nnUNet_preprocessed}'
    export nnUNet_results='${nnUNet_results}'
    nnUNetv2_plan_and_preprocess -d ${DATASET_ID} --verify_dataset_integrity -c 3d_fullres
"

echo "=== Disk usage after preprocessing ==="
df -h /
du -sh ${nnUNet_raw} ${nnUNet_preprocessed}

echo "=== Step 3: Training (${NUM_EPOCHS} epochs) started at $(date) ==="

# Write a training wrapper that uploads checkpoints periodically and on completion
cat > /tmp/train_and_upload.sh << 'TRAINSCRIPT'
#!/bin/bash
set -e

export nnUNet_raw="NNUNET_RAW_PLACEHOLDER"
export nnUNet_preprocessed="NNUNET_PREPROCESSED_PLACEHOLDER"
export nnUNet_results="NNUNET_RESULTS_PLACEHOLDER"

S3_BUCKET="S3_BUCKET_PLACEHOLDER"
OUTPUT_S3_PREFIX="OUTPUT_S3_PREFIX_PLACEHOLDER"
DATASET_ID=DATASET_ID_PLACEHOLDER
DATASET_NAME="DATASET_NAME_PLACEHOLDER"
NUM_EPOCHS=NUM_EPOCHS_PLACEHOLDER

TRAINER="nnUNetTrainer_${NUM_EPOCHS}epochs"
MODEL_DIR="${nnUNet_results}/${DATASET_NAME}/${TRAINER}__nnUNetPlans__3d_fullres"

WORK_DIR_PLACEHOLDER="WORK_DIR_PLACEHOLDER"
PREPROCESSED_PLANS="${nnUNet_preprocessed}/${DATASET_NAME}"

upload_checkpoint() {
    echo "=== Uploading to S3 at $(date) ==="

    # Model checkpoints + plans (the critical outputs)
    aws s3 sync "${MODEL_DIR}/" "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/model/" \
        --region us-east-1 \
        --exclude "*.npz" \
        --exclude "debug.json"

    # Preprocessed plans (needed for inference without re-preprocessing)
    if [ -d "${PREPROCESSED_PLANS}" ]; then
        aws s3 sync "${PREPROCESSED_PLANS}/" "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/preprocessed_plans/" \
            --region us-east-1 \
            --exclude "*.npz" \
            --exclude "*.npy"
    fi

    # Training log
    if [ -f "${WORK_DIR_PLACEHOLDER}/nnunet_training.log" ]; then
        aws s3 cp "${WORK_DIR_PLACEHOLDER}/nnunet_training.log" \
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
}

# Start training
nnUNetv2_train ${DATASET_ID} 3d_fullres all -tr ${TRAINER} --npz &
TRAIN_PID=$!

# Periodically upload checkpoints while training runs
while kill -0 $TRAIN_PID 2>/dev/null; do
    sleep 1800  # every 30 minutes
    if kill -0 $TRAIN_PID 2>/dev/null; then
        upload_checkpoint || true
    fi
done

wait $TRAIN_PID
TRAIN_EXIT=$?

echo "=== Training finished with exit code ${TRAIN_EXIT} at $(date) ==="

# Final upload
upload_checkpoint

exit $TRAIN_EXIT
TRAINSCRIPT

# Substitute placeholders
sed -i "s|NNUNET_RAW_PLACEHOLDER|${nnUNet_raw}|g" /tmp/train_and_upload.sh
sed -i "s|NNUNET_PREPROCESSED_PLACEHOLDER|${nnUNet_preprocessed}|g" /tmp/train_and_upload.sh
sed -i "s|NNUNET_RESULTS_PLACEHOLDER|${nnUNet_results}|g" /tmp/train_and_upload.sh
sed -i "s|S3_BUCKET_PLACEHOLDER|${S3_BUCKET}|g" /tmp/train_and_upload.sh
sed -i "s|OUTPUT_S3_PREFIX_PLACEHOLDER|${OUTPUT_S3_PREFIX}|g" /tmp/train_and_upload.sh
sed -i "s|DATASET_ID_PLACEHOLDER|${DATASET_ID}|g" /tmp/train_and_upload.sh
sed -i "s|DATASET_NAME_PLACEHOLDER|${DATASET_NAME}|g" /tmp/train_and_upload.sh
sed -i "s|NUM_EPOCHS_PLACEHOLDER|${NUM_EPOCHS}|g" /tmp/train_and_upload.sh
sed -i "s|WORK_DIR_PLACEHOLDER|${WORK_DIR}|g" /tmp/train_and_upload.sh

chmod +x /tmp/train_and_upload.sh
chown ubuntu:ubuntu /tmp/train_and_upload.sh

# Run training as ubuntu user, log output, auto-shutdown on completion
su - ubuntu -c "nohup bash /tmp/train_and_upload.sh > ${WORK_DIR}/nnunet_training.log 2>&1; \
    echo 'Training complete, initiating shutdown'; \
    sudo shutdown -h +5 'nnU-Net training complete, shutting down'" &

echo "=== Setup complete at $(date). Training running in background. ==="
echo "=== Instance will auto-shutdown 5 minutes after training finishes. ==="
