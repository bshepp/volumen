# Download extended training results from S3
# Usage: .\aws\download-ext-results.ps1

$ErrorActionPreference = "Stop"
$Bucket = "vesuvius-challenge-training-290318"
$Prefix = "outputs_ext_nnunet"
$LocalDir = "outputs_aws/ext_nnunet"

Write-Host "Downloading extended nnU-Net training results to $LocalDir ..."

New-Item -ItemType Directory -Force -Path $LocalDir | Out-Null
New-Item -ItemType Directory -Force -Path "$LocalDir/model" | Out-Null
New-Item -ItemType Directory -Force -Path "$LocalDir/preprocessed_plans" | Out-Null
New-Item -ItemType Directory -Force -Path "$LocalDir/metrics" | Out-Null

Write-Host ""
Write-Host "--- Model checkpoints ---"
aws s3 sync "s3://$Bucket/$Prefix/model/" "$LocalDir/model/" --region us-east-1

Write-Host ""
Write-Host "--- Preprocessed plans ---"
aws s3 sync "s3://$Bucket/$Prefix/preprocessed_plans/" "$LocalDir/preprocessed_plans/" --region us-east-1

Write-Host ""
Write-Host "--- Metrics ---"
aws s3 sync "s3://$Bucket/$Prefix/metrics/" "$LocalDir/metrics/" --region us-east-1

Write-Host ""
Write-Host "--- Logs ---"
aws s3 cp "s3://$Bucket/$Prefix/nnunet_training.log" "$LocalDir/nnunet_training.log" --region us-east-1 2>$null
aws s3 cp "s3://$Bucket/$Prefix/vesuvius-setup.log" "$LocalDir/vesuvius-setup.log" --region us-east-1 2>$null

Write-Host ""
Write-Host "--- Dataset info ---"
aws s3 cp "s3://$Bucket/$Prefix/dataset.json" "$LocalDir/dataset.json" --region us-east-1 2>$null
aws s3 cp "s3://$Bucket/$Prefix/id_mapping.csv" "$LocalDir/id_mapping.csv" --region us-east-1 2>$null

Write-Host ""
Write-Host "Download complete. Results in: $LocalDir"
Write-Host ""

# Show what we got
Get-ChildItem -Recurse $LocalDir | Format-Table Name, Length, LastWriteTime -AutoSize
