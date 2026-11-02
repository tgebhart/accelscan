#!/bin/bash -e
# Launch one EC2 spot instance in us-east-1 that runs arXiv stage 1 for a YYMM slice
# (scripts/ec2_stage1_bootstrap.sh) and terminates itself when the scan exits.
#
#   scripts/ec2_launch_stage1.sh 2607-2610 0.4.0          # range, output registry version
#   INSTANCE_TYPE=c7i.4xlarge scripts/ec2_launch_stage1.sh 2607-2610 0.4.0
#   DRY_RUN=1 scripts/ec2_launch_stage1.sh 2607-2610 0.4.0     # permission check only
#
# Run from the repo root on a machine with the aws CLI. Credentials:
#   - MSI S3 keys (where outputs are written): AWS_ACCESS_KEY_ID/SECRET from .env
#   - AWS keys for the requester-pays s3://arxiv reads: the local aws CLI profile
#     ($AWS_PROFILE, default "default")
# Both travel in the instance's user-data. Anyone in the AWS account who can call
# ec2:DescribeInstanceAttribute can read them; the instance is short-lived.
#
# The instance clones ACCELSCAN_REF (default main) from GitHub, so the code it runs
# is whatever has been pushed, not this working tree.
#
# No key pair is attached; follow progress with
#   aws ec2 get-console-output --region us-east-1 --instance-id <id> --latest --output text
# or by counting .done markers on MSI S3. A failed scan also terminates the instance;
# re-launching the same range resumes from the .done markers.
set -o pipefail
YYMM_RANGE="${1:?usage: $0 YYMM-YYMM [registry_version]}"
REGISTRY_VERSION="${2:-}"
INSTANCE_TYPE="${INSTANCE_TYPE:-c7i.8xlarge}"
PROFILE="${AWS_PROFILE:-default}"

MSI_KEY=$(set -a; source .env; echo "$AWS_ACCESS_KEY_ID")
MSI_SECRET=$(set -a; source .env; echo "$AWS_SECRET_ACCESS_KEY")
ARXIV_KEY=$(env -u AWS_ACCESS_KEY_ID -u AWS_SECRET_ACCESS_KEY aws configure get aws_access_key_id --profile "$PROFILE")
ARXIV_SECRET=$(env -u AWS_ACCESS_KEY_ID -u AWS_SECRET_ACCESS_KEY aws configure get aws_secret_access_key --profile "$PROFILE")
: "${MSI_KEY:?no AWS_ACCESS_KEY_ID in .env}" "${ARXIV_KEY:?no aws_access_key_id in profile $PROFILE}"

USERDATA=$(mktemp)
trap 'rm -f "$USERDATA"' EXIT
{
  echo '#!/bin/bash -e'
  echo "trap 'shutdown -h now' EXIT"
  echo "export YYMM_RANGE='$YYMM_RANGE' REGISTRY_VERSION='$REGISTRY_VERSION'"
  echo "export ACCELSCAN_REF='${ACCELSCAN_REF:-main}'"
  echo "export AWS_ACCESS_KEY_ID='$MSI_KEY' AWS_SECRET_ACCESS_KEY='$MSI_SECRET'"
  echo "export ARXIV_AWS_ACCESS_KEY_ID='$ARXIV_KEY' ARXIV_AWS_SECRET_ACCESS_KEY='$ARXIV_SECRET'"
  tail -n +2 scripts/ec2_stage1_bootstrap.sh
} > "$USERDATA"

# the AWS CLI must not pick up the MSI keys if they are exported in this shell
env -u AWS_ACCESS_KEY_ID -u AWS_SECRET_ACCESS_KEY aws ec2 run-instances --profile "$PROFILE" --region us-east-1 --instance-type "$INSTANCE_TYPE" --image-id resolve:ssm:/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --instance-market-options MarketType=spot --instance-initiated-shutdown-behavior terminate --user-data "file://$USERDATA" --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=accelscan-stage1-$YYMM_RANGE}]" ${DRY_RUN:+--dry-run} --query 'Instances[0].InstanceId' --output text
