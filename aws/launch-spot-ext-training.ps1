# Launch spot instance for nnU-Net training on extended dataset (Kaggle + external fragments)
#
# Prerequisites:
#   1. Upload code to S3:  .\aws\upload-code-to-s3.ps1
#   2. Kaggle data already on S3:  s3://vesuvius-challenge-training-290318/data/
#   3. Fragment data downloaded on-instance from public S3
#
# Instance downloads fragments from public Vesuvius S3, auto-labels them,
# combines with Kaggle data into Dataset012, then trains nnU-Net.
#
# Spot safety:
#   - Spot interruption handler polls metadata every 5s
#   - Periodic S3 checkpoint sync every 15 min
#   - Auto-resume from S3 checkpoints on relaunch
#   - Auto-shutdown 5 min after training completes
#
# Uses p3.2xlarge (V100 16GB) — G-family spot quota is 0, P-family is 384.
# Estimated cost: ~$4-6 (spot ~$0.38/hr x 10-14 hrs)
# To resume after interruption: just re-run this script.

$ErrorActionPreference = "Stop"

$userData = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes("$PSScriptRoot\user-data-ext-bootstrap.sh"))

Write-Host "Launching spot instance for extended dataset nnU-Net training..."
Write-Host "  Instance: p3.2xlarge (V100 16GB)"
Write-Host "  Dataset: Dataset012_VesuviusExtended (Kaggle + PHerc1447 fragments)"
Write-Host "  Epochs: 200"
Write-Host "  S3 sync: every 15 min"
Write-Host "  Spot handler: active"
Write-Host ""

$result = aws ec2 run-instances `
  --image-id ami-0016081b488c7376d `
  --instance-type p3.2xlarge `
  --key-name 3body-compute `
  --security-group-ids sg-01db2d9932427a00a `
  --subnet-id subnet-0e58bf22b319ab3cc `
  --iam-instance-profile Name=vesuvius-training-profile `
  --instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time","InstanceInterruptionBehavior":"terminate"}}' `
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":200,"VolumeType":"gp3","DeleteOnTermination":true}}]' `
  --user-data $userData `
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=vesuvius-ext-training},{Key=Project,Value=vesuvius-challenge},{Key=Pipeline,Value=ext-nnunet}]' `
  --region us-east-1 2>&1

Write-Host $result
Write-Host ""

# Extract instance ID
$instanceId = ($result | ConvertFrom-Json).Instances[0].InstanceId
Write-Host "Instance ID: $instanceId"
Write-Host ""
Write-Host "Monitor commands:"
Write-Host "  # Wait for IP"
Write-Host "  aws ec2 describe-instances --instance-ids $instanceId --query 'Reservations[0].Instances[0].PublicIpAddress' --output text --region us-east-1"
Write-Host ""
Write-Host "  # SSH in"
Write-Host "  ssh -i ~/.ssh/3body-compute.pem ubuntu@<IP>"
Write-Host "  tail -f /home/ubuntu/vesuvius/nnunet_training.log"
Write-Host ""
Write-Host "  # Check setup log"
Write-Host "  ssh -i ~/.ssh/3body-compute.pem ubuntu@<IP> sudo cat /var/log/vesuvius-setup.log"
Write-Host ""
Write-Host "  # Check S3 for checkpoints"
Write-Host "  aws s3 ls s3://vesuvius-challenge-training-290318/outputs_ext_nnunet/model/ --region us-east-1 --recursive"
Write-Host ""
Write-Host "  # Check metrics"
Write-Host "  aws s3 cp s3://vesuvius-challenge-training-290318/outputs_ext_nnunet/metrics/metrics.jsonl - --region us-east-1"
Write-Host ""
Write-Host "If interrupted, just re-run this script - it auto-resumes from S3 checkpoints."
