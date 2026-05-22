# Launch spot instance for nnU-Net training
# Prerequisites:
#   1. Upload code to S3:  .\aws\upload-code-to-s3.ps1
#   2. Data already on S3:  s3://vesuvius-challenge-training-290318/data/
#
# Uses p3.2xlarge (V100 16GB) — G-family spot quota is 0, P-family is 384.
# Estimated cost: ~$4-5 (spot ~$0.38/hr x 10-14 hrs)
# Instance auto-shuts down after training completes.

$userData = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes("$PSScriptRoot\user-data-nnunet.sh"))

aws ec2 run-instances `
  --image-id ami-0016081b488c7376d `
  --instance-type p3.2xlarge `
  --key-name 3body-compute `
  --security-group-ids sg-01db2d9932427a00a `
  --subnet-id subnet-0e58bf22b319ab3cc `
  --iam-instance-profile Name=vesuvius-training-profile `
  --instance-market-options '{\"MarketType\":\"spot\",\"SpotOptions\":{\"SpotInstanceType\":\"one-time\",\"InstanceInterruptionBehavior\":\"terminate\"}}' `
  --block-device-mappings '[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":150,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]' `
  --user-data $userData `
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=vesuvius-nnunet-training},{Key=Project,Value=vesuvius-challenge},{Key=Pipeline,Value=nnunet}]' `
  --region us-east-1
