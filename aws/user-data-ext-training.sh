#!/bin/bash
set -ex
exec > /var/log/vesuvius-setup.log 2>&1
echo "=== Vesuvius Extended Dataset nnU-Net training setup started at $(date) ==="

# ─── Configuration ───────────────────────────────────────────────────────────
S3_BUCKET="vesuvius-challenge-training-290318"
WORK_DIR="/home/ubuntu/vesuvius"
DATA_DIR="${WORK_DIR}/data/vesuvius-challenge-surface-detection"
CODE_DIR="${WORK_DIR}/code"
EXT_DIR="${WORK_DIR}/data/external"
METRICS_DIR="${WORK_DIR}/metrics"
OUTPUT_S3_PREFIX="outputs_ext_nnunet"

NNUNET_BASE="${WORK_DIR}/nnunet_work"
export nnUNet_raw="${NNUNET_BASE}/nnUNet_raw"
export nnUNet_preprocessed="${NNUNET_BASE}/nnUNet_preprocessed"
export nnUNet_results="${NNUNET_BASE}/nnUNet_results"

DATASET_ID=12
DATASET_NAME="Dataset012_VesuviusExtended"
NUM_EPOCHS=200
CHECKPOINT_INTERVAL=900  # S3 sync every 15 min
SPOT_CHECK_INTERVAL=5    # spot interruption check every 5s

SCROLL="PHerc1447"
SEGMENTS="0,1,2"

sleep 10

# ─── Directory Setup ─────────────────────────────────────────────────────────
mkdir -p "${WORK_DIR}" "${NNUNET_BASE}" "${nnUNet_raw}" "${nnUNet_preprocessed}" "${nnUNet_results}"
mkdir -p "${EXT_DIR}" "${METRICS_DIR}"
chown -R ubuntu:ubuntu "${WORK_DIR}"

echo "=== Adding swap space ==="
fallocate -l 8G /swapfile
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile

# ─── Download Code ───────────────────────────────────────────────────────────
echo "=== Downloading code from S3 ==="
aws s3 sync "s3://${S3_BUCKET}/code/" "${CODE_DIR}/" --region us-east-1

# ─── Download Kaggle Data ────────────────────────────────────────────────────
echo "=== Downloading Kaggle competition data from S3 ==="
mkdir -p "${DATA_DIR}"
aws s3 sync "s3://${S3_BUCKET}/data/vesuvius-challenge-surface-detection/" "${DATA_DIR}/" --region us-east-1

echo "=== Kaggle data download complete ==="
ls -la "${DATA_DIR}/"
df -h /

# ─── Download External Fragment Data ─────────────────────────────────────────
echo "=== Downloading external fragment data from public S3 ==="
cd "${CODE_DIR}"
pip install --upgrade pip
pip install nnunetv2 tifffile imagecodecs scikit-image zarr

python3 -u -m src_external.download \
    --output-dir "${EXT_DIR}" \
    --scroll "${SCROLL}" \
    --segment "${SEGMENTS}"

echo "=== External data download complete ==="

# Collect downloaded volumes into a flat volumes/ directory for auto_label
mkdir -p "${EXT_DIR}/volumes"
for seg_dir in "${EXT_DIR}"/PHerc*_seg*/; do
    for tif in "${seg_dir}"/*.tif; do
        [ -f "$tif" ] && ln -sf "$tif" "${EXT_DIR}/volumes/$(basename $tif)"
    done
done
echo "Volumes directory:"
ls -la "${EXT_DIR}/volumes/"

# ─── Auto-Label External Data ────────────────────────────────────────────────
echo "=== Auto-labeling external volumes ==="
python3 -u -m src_external.auto_label \
    --input-dir "${EXT_DIR}/volumes" \
    --output-dir "${EXT_DIR}/labels"

echo "=== Auto-labeling complete ==="
ls -la "${EXT_DIR}/labels/"

# ─── Convert to nnU-Net Format ───────────────────────────────────────────────
echo "=== Converting combined data to nnU-Net format ==="
python3 -u -m src_external.convert_dataset \
    --kaggle-dir "${DATA_DIR}" \
    --fragment-dir "${EXT_DIR}" \
    --output-dir "${nnUNet_raw}/${DATASET_NAME}" \
    --fragment-spacing 3.24

echo "=== Dataset conversion complete ==="
ls -la "${nnUNet_raw}/${DATASET_NAME}/"
cat "${nnUNet_raw}/${DATASET_NAME}/dataset.json"

# ─── GPU Status ──────────────────────────────────────────────────────────────
# Limit data loader workers to prevent OOM on fragment volumes
export nnUNet_n_proc_DA=4

echo "=== GPU Status ==="
nvidia-smi
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"

# ─── Register Custom Trainer ─────────────────────────────────────────────────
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

# ─── Plan and Preprocess ─────────────────────────────────────────────────────
echo "=== Planning and preprocessing ==="
chown -R ubuntu:ubuntu "${WORK_DIR}"
su - ubuntu -c "
    export nnUNet_raw='${nnUNet_raw}'
    export nnUNet_preprocessed='${nnUNet_preprocessed}'
    export nnUNet_results='${nnUNet_results}'
    nnUNetv2_plan_and_preprocess -d ${DATASET_ID} --verify_dataset_integrity -c 3d_fullres
"

echo "=== Disk usage after preprocessing ==="
df -h /
du -sh ${nnUNet_raw} ${nnUNet_preprocessed}

# ─── Check for Existing Checkpoints (Resume Support) ─────────────────────────
TRAINER="nnUNetTrainer_${NUM_EPOCHS}epochs"
MODEL_DIR="${nnUNet_results}/${DATASET_NAME}/${TRAINER}__nnUNetPlans__3d_fullres"
RESUME_FLAG=""

echo "=== Checking S3 for existing checkpoints ==="
EXISTING=$(aws s3 ls "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/model/fold_all/" --region us-east-1 2>/dev/null | grep -c "checkpoint_" || true)
if [ "$EXISTING" -gt 0 ]; then
    echo "Found existing checkpoints on S3, downloading for resume..."
    mkdir -p "${MODEL_DIR}/fold_all"
    aws s3 sync "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/model/" "${MODEL_DIR}/" --region us-east-1
    RESUME_FLAG="--c"
    echo "Will resume training from existing checkpoint"
else
    echo "No existing checkpoints found, starting fresh"
fi

# ─── Write Training + Monitoring Script ──────────────────────────────────────
cat > /tmp/train_and_monitor.sh << 'TRAINSCRIPT'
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
CHECKPOINT_INTERVAL=CHECKPOINT_INTERVAL_PLACEHOLDER
SPOT_CHECK_INTERVAL=SPOT_CHECK_INTERVAL_PLACEHOLDER
RESUME_FLAG="RESUME_FLAG_PLACEHOLDER"

WORK_DIR="WORK_DIR_PLACEHOLDER"
METRICS_DIR="METRICS_DIR_PLACEHOLDER"
TRAINER="nnUNetTrainer_${NUM_EPOCHS}epochs"
MODEL_DIR="${nnUNet_results}/${DATASET_NAME}/${TRAINER}__nnUNetPlans__3d_fullres"
PREPROCESSED_PLANS="${nnUNet_preprocessed}/${DATASET_NAME}"

export nnUNet_n_proc_DA=4

TRAINING_PID=""
SPOT_INTERRUPTED=false
UPLOAD_LOCK="/tmp/upload.lock"
METRICS_LOG="${METRICS_DIR}/metrics.jsonl"
TRAINING_START=$(date +%s)

# ─── Metrics Collection ──────────────────────────────────────────────────────
collect_metrics() {
    local now=$(date +%s)
    local elapsed=$(( now - TRAINING_START ))
    local gpu_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null || echo "N/A")
    local gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "N/A")
    local gpu_temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo "N/A")
    local disk_used=$(df -h / | tail -1 | awk '{print $3}')
    local disk_pct=$(df -h / | tail -1 | awk '{print $5}')
    local ram_used=$(free -m | awk '/^Mem:/{print $3}')
    local ram_total=$(free -m | awk '/^Mem:/{print $2}')

    local epoch="unknown"
    local train_loss="N/A"
    if [ -d "${MODEL_DIR}/fold_all" ]; then
        local progress_file="${MODEL_DIR}/fold_all/progress.png"
        local log_file=$(ls -t ${MODEL_DIR}/fold_all/training_log_*.txt 2>/dev/null | head -1)
        if [ -n "$log_file" ]; then
            epoch=$(tail -1 "$log_file" 2>/dev/null | awk '{print $1}' || echo "unknown")
            train_loss=$(tail -1 "$log_file" 2>/dev/null | awk '{print $2}' || echo "N/A")
        fi
    fi

    echo "{\"timestamp\":\"$(date -Iseconds)\",\"elapsed_s\":${elapsed},\"epoch\":\"${epoch}\",\"train_loss\":\"${train_loss}\",\"gpu_util_pct\":\"${gpu_util}\",\"gpu_mem_mb\":\"${gpu_mem}\",\"gpu_temp_c\":\"${gpu_temp}\",\"disk_used\":\"${disk_used}\",\"disk_pct\":\"${disk_pct}\",\"ram_used_mb\":${ram_used},\"ram_total_mb\":${ram_total}}" >> "${METRICS_LOG}"
}

# ─── S3 Upload ────────────────────────────────────────────────────────────────
upload_to_s3() {
    local reason="${1:-periodic}"

    if [ -f "${UPLOAD_LOCK}" ]; then
        echo "[$(date)] Upload already in progress, skipping (reason: ${reason})"
        return
    fi
    touch "${UPLOAD_LOCK}"

    echo "=== S3 upload (${reason}) at $(date) ==="

    # Model checkpoints
    if [ -d "${MODEL_DIR}" ]; then
        aws s3 sync "${MODEL_DIR}/" "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/model/" \
            --region us-east-1 \
            --exclude "*.npz" \
            --exclude "debug.json" || true
    fi

    # Preprocessed plans (needed for inference)
    if [ -d "${PREPROCESSED_PLANS}" ]; then
        aws s3 sync "${PREPROCESSED_PLANS}/" "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/preprocessed_plans/" \
            --region us-east-1 \
            --exclude "*.npz" \
            --exclude "*.npy" || true
    fi

    # Metrics
    if [ -d "${METRICS_DIR}" ]; then
        aws s3 sync "${METRICS_DIR}/" "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/metrics/" \
            --region us-east-1 || true
    fi

    # Training log
    if [ -f "${WORK_DIR}/nnunet_training.log" ]; then
        aws s3 cp "${WORK_DIR}/nnunet_training.log" \
            "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/nnunet_training.log" \
            --region us-east-1 || true
    fi

    # Setup log
    if [ -f "/var/log/vesuvius-setup.log" ]; then
        aws s3 cp "/var/log/vesuvius-setup.log" \
            "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/vesuvius-setup.log" \
            --region us-east-1 || true
    fi

    # Dataset info
    aws s3 cp "${nnUNet_raw}/${DATASET_NAME}/dataset.json" \
        "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/dataset.json" \
        --region us-east-1 || true
    aws s3 cp "${nnUNet_raw}/${DATASET_NAME}/id_mapping.csv" \
        "s3://${S3_BUCKET}/${OUTPUT_S3_PREFIX}/id_mapping.csv" \
        --region us-east-1 || true

    rm -f "${UPLOAD_LOCK}"
    echo "=== S3 upload (${reason}) complete ==="
}

# ─── Spot Interruption Handler ────────────────────────────────────────────────
TOKEN=$(curl -s -X PUT "http://169.254.169.254/latest/api/token" \
    -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")

check_spot_interruption() {
    local response=$(curl -s -o /dev/null -w "%{http_code}" \
        -H "X-aws-ec2-metadata-token: ${TOKEN}" \
        "http://169.254.169.254/latest/meta-data/spot/instance-action" 2>/dev/null)
    if [ "$response" = "200" ]; then
        return 0  # interruption detected
    fi
    return 1
}

spot_interruption_monitor() {
    echo "[$(date)] Spot interruption monitor started (checking every ${SPOT_CHECK_INTERVAL}s)"
    while true; do
        if check_spot_interruption; then
            SPOT_INTERRUPTED=true
            echo ""
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!! SPOT INTERRUPTION DETECTED at $(date) !!!"
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo ""

            collect_metrics

            # Send SIGTERM to nnU-Net training so it saves gracefully
            if [ -n "$TRAINING_PID" ] && kill -0 "$TRAINING_PID" 2>/dev/null; then
                echo "[$(date)] Sending SIGTERM to training (PID ${TRAINING_PID})"
                kill -TERM "$TRAINING_PID" 2>/dev/null || true
                sleep 10
            fi

            # Emergency upload — we have ~2 min from detection
            echo "[$(date)] Emergency checkpoint upload..."
            upload_to_s3 "SPOT_INTERRUPTION"

            echo "[$(date)] Emergency upload complete. Instance will be reclaimed shortly."
            exit 0
        fi
        sleep ${SPOT_CHECK_INTERVAL}
    done
}

# ─── Periodic Checkpoint Sync ─────────────────────────────────────────────────
periodic_sync() {
    echo "[$(date)] Periodic sync started (every ${CHECKPOINT_INTERVAL}s)"
    while true; do
        sleep ${CHECKPOINT_INTERVAL}
        if kill -0 "$TRAINING_PID" 2>/dev/null; then
            collect_metrics
            upload_to_s3 "periodic"
        else
            break
        fi
    done
}

# ─── Start Background Monitors ───────────────────────────────────────────────
echo "[$(date)] Starting background monitors..."
spot_interruption_monitor &
SPOT_PID=$!

# ─── Start Training ──────────────────────────────────────────────────────────
echo "[$(date)] Starting nnU-Net training (${NUM_EPOCHS} epochs)..."

if [ -n "${RESUME_FLAG}" ]; then
    echo "[$(date)] Resuming from checkpoint"
    nnUNetv2_train ${DATASET_ID} 3d_fullres all -tr ${TRAINER} --npz ${RESUME_FLAG} &
else
    echo "[$(date)] Starting fresh training"
    nnUNetv2_train ${DATASET_ID} 3d_fullres all -tr ${TRAINER} --npz &
fi
TRAINING_PID=$!
echo "[$(date)] Training PID: ${TRAINING_PID}"

# Start periodic sync now that we have the training PID
periodic_sync &
SYNC_PID=$!

# Initial metrics
sleep 30
collect_metrics

# Wait for training to finish
wait $TRAINING_PID
TRAIN_EXIT=$?

echo ""
echo "=== Training finished with exit code ${TRAIN_EXIT} at $(date) ==="
echo ""

# Kill background processes
kill $SPOT_PID 2>/dev/null || true
kill $SYNC_PID 2>/dev/null || true

# Final metrics
collect_metrics

# Final upload with all data
echo "[$(date)] Final upload..."
upload_to_s3 "TRAINING_COMPLETE"

# Generate summary report
python3 - << 'PYEOF'
import json, os

metrics_file = os.environ.get("METRICS_DIR", "/home/ubuntu/vesuvius/metrics") + "/metrics.jsonl"
if not os.path.exists(metrics_file):
    print("No metrics file found")
    exit(0)

metrics = []
with open(metrics_file) as f:
    for line in f:
        line = line.strip()
        if line:
            metrics.append(json.loads(line))

if not metrics:
    print("No metrics collected")
    exit(0)

print("\n=== TRAINING SUMMARY ===")
print(f"Total entries: {len(metrics)}")
print(f"Start: {metrics[0]['timestamp']}")
print(f"End:   {metrics[-1]['timestamp']}")
elapsed_h = metrics[-1]['elapsed_s'] / 3600
print(f"Duration: {elapsed_h:.1f} hours")
print(f"Last epoch: {metrics[-1].get('epoch', 'unknown')}")
print(f"Last train loss: {metrics[-1].get('train_loss', 'N/A')}")
print(f"Peak GPU util: {max(float(m['gpu_util_pct']) for m in metrics if m['gpu_util_pct'] != 'N/A'):.0f}%")
print(f"Peak GPU temp: {max(float(m['gpu_temp_c']) for m in metrics if m['gpu_temp_c'] != 'N/A'):.0f}°C")
print("========================\n")

summary_path = os.path.dirname(metrics_file) + "/training_summary.json"
with open(summary_path, "w") as f:
    json.dump({
        "duration_hours": round(elapsed_h, 2),
        "num_entries": len(metrics),
        "last_epoch": metrics[-1].get("epoch"),
        "last_train_loss": metrics[-1].get("train_loss"),
        "start": metrics[0]["timestamp"],
        "end": metrics[-1]["timestamp"],
    }, f, indent=2)
print(f"Summary saved to {summary_path}")
PYEOF

# Upload summary
upload_to_s3 "FINAL_SUMMARY"

echo "[$(date)] All done. Shutting down in 5 minutes."
exit $TRAIN_EXIT
TRAINSCRIPT

# ─── Substitute Placeholders ─────────────────────────────────────────────────
sed -i "s|NNUNET_RAW_PLACEHOLDER|${nnUNet_raw}|g" /tmp/train_and_monitor.sh
sed -i "s|NNUNET_PREPROCESSED_PLACEHOLDER|${nnUNet_preprocessed}|g" /tmp/train_and_monitor.sh
sed -i "s|NNUNET_RESULTS_PLACEHOLDER|${nnUNet_results}|g" /tmp/train_and_monitor.sh
sed -i "s|S3_BUCKET_PLACEHOLDER|${S3_BUCKET}|g" /tmp/train_and_monitor.sh
sed -i "s|OUTPUT_S3_PREFIX_PLACEHOLDER|${OUTPUT_S3_PREFIX}|g" /tmp/train_and_monitor.sh
sed -i "s|DATASET_ID_PLACEHOLDER|${DATASET_ID}|g" /tmp/train_and_monitor.sh
sed -i "s|DATASET_NAME_PLACEHOLDER|${DATASET_NAME}|g" /tmp/train_and_monitor.sh
sed -i "s|NUM_EPOCHS_PLACEHOLDER|${NUM_EPOCHS}|g" /tmp/train_and_monitor.sh
sed -i "s|CHECKPOINT_INTERVAL_PLACEHOLDER|${CHECKPOINT_INTERVAL}|g" /tmp/train_and_monitor.sh
sed -i "s|SPOT_CHECK_INTERVAL_PLACEHOLDER|${SPOT_CHECK_INTERVAL}|g" /tmp/train_and_monitor.sh
sed -i "s|RESUME_FLAG_PLACEHOLDER|${RESUME_FLAG}|g" /tmp/train_and_monitor.sh
sed -i "s|WORK_DIR_PLACEHOLDER|${WORK_DIR}|g" /tmp/train_and_monitor.sh
sed -i "s|METRICS_DIR_PLACEHOLDER|${METRICS_DIR}|g" /tmp/train_and_monitor.sh

chmod +x /tmp/train_and_monitor.sh
chown ubuntu:ubuntu /tmp/train_and_monitor.sh

# ─── Launch Training + Auto-Shutdown ─────────────────────────────────────────
echo "=== Step 3: Training started at $(date) ==="

su - ubuntu -c "
    export METRICS_DIR='${METRICS_DIR}'
    nohup bash /tmp/train_and_monitor.sh > ${WORK_DIR}/nnunet_training.log 2>&1; \
    echo 'Training complete, initiating shutdown'; \
    sudo shutdown -h +5 'nnU-Net extended training complete, shutting down'
" &

echo "=== Setup complete at $(date). Training running in background. ==="
echo "=== Instance will auto-shutdown 5 minutes after training finishes. ==="
echo "=== Spot interruption handler active. ==="
echo "=== Periodic S3 sync every ${CHECKPOINT_INTERVAL}s. ==="
