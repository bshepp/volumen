# Check extended dataset nnU-Net training status
# Reads metrics from S3 without needing SSH access.
# Usage: .\aws\check-ext-training.ps1

$ErrorActionPreference = "Stop"
$Bucket = "vesuvius-challenge-training-290318"
$Prefix = "outputs_ext_nnunet"

Write-Host "=== Vesuvius Extended Training Status ==="
Write-Host ""

# Check for metrics
Write-Host "--- Latest Metrics ---"
try {
    $metrics = aws s3 cp "s3://$Bucket/$Prefix/metrics/metrics.jsonl" - --region us-east-1 2>$null
    if ($metrics) {
        $lines = $metrics -split "`n" | Where-Object { $_.Trim() }
        $last = $lines[-1] | ConvertFrom-Json
        Write-Host "  Timestamp:  $($last.timestamp)"
        Write-Host "  Elapsed:    $([math]::Round($last.elapsed_s / 3600, 1)) hours"
        Write-Host "  Epoch:      $($last.epoch)"
        Write-Host "  Train Loss: $($last.train_loss)"
        Write-Host "  GPU Util:   $($last.gpu_util_pct)%"
        Write-Host "  GPU Temp:   $($last.gpu_temp_c)°C"
        Write-Host "  GPU Mem:    $($last.gpu_mem_mb) MB"
        Write-Host "  Disk Used:  $($last.disk_used) ($($last.disk_pct))"
        Write-Host "  RAM:        $($last.ram_used_mb) / $($last.ram_total_mb) MB"
        Write-Host "  Entries:    $($lines.Count)"
    } else {
        Write-Host "  No metrics yet (training may still be setting up)"
    }
} catch {
    Write-Host "  No metrics available yet"
}

Write-Host ""
Write-Host "--- Checkpoints on S3 ---"
aws s3 ls "s3://$Bucket/$Prefix/model/" --region us-east-1 --recursive 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "  No checkpoints yet"
}

Write-Host ""
Write-Host "--- Training Summary ---"
try {
    $summary = aws s3 cp "s3://$Bucket/$Prefix/metrics/training_summary.json" - --region us-east-1 2>$null
    if ($summary) {
        $s = $summary | ConvertFrom-Json
        Write-Host "  Duration:    $($s.duration_hours) hours"
        Write-Host "  Last Epoch:  $($s.last_epoch)"
        Write-Host "  Last Loss:   $($s.last_train_loss)"
        Write-Host "  Start:       $($s.start)"
        Write-Host "  End:         $($s.end)"
    } else {
        Write-Host "  Training still in progress (no summary yet)"
    }
} catch {
    Write-Host "  Training still in progress (no summary yet)"
}

Write-Host ""
Write-Host "--- Running Instances ---"
aws ec2 describe-instances `
    --filters "Name=tag:Pipeline,Values=ext-nnunet" "Name=instance-state-name,Values=running,pending" `
    --query "Reservations[].Instances[].[InstanceId,PublicIpAddress,LaunchTime,State.Name]" `
    --output table `
    --region us-east-1 2>$null

Write-Host ""
