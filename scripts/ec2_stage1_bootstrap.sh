#!/bin/bash -e
# EC2 user-data: run arXiv stage 1 in us-east-1, write results to MSI S3.
#
# WHY EC2: reading s3://arxiv (requester-pays) from EC2 in us-east-1 costs $0 in
# transfer; reading the same 2.9 TB from MSI is AWS internet egress (~$260). Only
# stage 1 moves -- it is CPU-only and needs neither vLLM nor torch. Everything
# after it (repack -> infer -> analytics) runs on MSI against the candidates this
# writes, so the handoff is just an S3 prefix.
#
# Ubuntu AMI (22.04 or 24.04). Launch one instance per YYMM slice; c7i.8xlarge
# spot is ~$0.30-0.50/h:
#   aws ec2 run-instances --region us-east-1 --instance-type c7i.8xlarge \
#     --image-id resolve:ssm:/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
#     --instance-market-options MarketType=spot \
#     --user-data file://scripts/ec2_stage1_bootstrap.sh \
#     --iam-instance-profile Name=<profile-that-can-read-requester-pays>
#
# Required in the environment (SSM parameters, or baked into user-data):
#   AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY   MSI keys, for writing outputs
#   ARXIV_AWS_ACCESS_KEY_ID / ..._SECRET        AWS keys, if no instance role
#   YYMM_RANGE                                  e.g. 9108-0512 (this slice)
# Optional: ACCELSCAN_REPO (default below), ACCELSCAN_REF (default main),
#   REGISTRY_VERSION   output prefix version, when appending months to an older
#                      extraction with an identical matcher (e.g. 0.4.0); see
#                      `arxiv_scan --registry-version`
set -o pipefail
: "${YYMM_RANGE:?set YYMM_RANGE, e.g. 9108-0512}"
ACCELSCAN_REPO="${ACCELSCAN_REPO:-github.com/tgebhart/accelscan.git}"
ACCELSCAN_REF="${ACCELSCAN_REF:-main}"

REGION=$(curl -s -X PUT http://169.254.169.254/latest/api/token \
  -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' \
  | xargs -I{} curl -s -H "X-aws-ec2-metadata-token: {}" \
    http://169.254.169.254/latest/meta-data/placement/region)
if [ "$REGION" != "us-east-1" ]; then
  echo "REFUSING: instance is in '$REGION', not us-east-1 -- that would bill egress." >&2
  exit 1
fi
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip git

# public repo, so a plain clone (add a token/deploy key here if it ever goes private)
git clone --depth 1 --branch "$ACCELSCAN_REF" "https://${ACCELSCAN_REPO}" /opt/accelscan
cd /opt/accelscan
git log --oneline -1                       # record the exact code being run

# A venv, because Ubuntu 24.04 marks the system Python externally-managed (PEP 668)
# and refuses `pip install`. Stage-1 deps only: no torch, no vllm, no bertopic.
python3 -m venv /opt/venv
/opt/venv/bin/pip install -q --upgrade pip
/opt/venv/bin/pip install -q polars boto3 orjson tenacity pyahocorasick pyyaml
PY=/opt/venv/bin/python

# registry/ is repo-relative, so run from the repo root (see accelscan/registry.py)
RV_ARGS=${REGISTRY_VERSION:+--registry-version $REGISTRY_VERSION}
$PY -m accelscan.arxiv_scan --dry-run --yymm "$YYMM_RANGE" $RV_ARGS | tail -25
# Up to 3 passes: a pass exits non-zero if any tar failed, and the next pass scans
# only tars still missing a .done marker. The failures this absorbs are transient
# writes to MSI S3 (the 2026-11 run lost ~2% of tars to intermittent
# CERTIFICATE_VERIFY_FAILED from s3.msi.umn.edu, not reproducible from MSI).
for attempt in 1 2 3; do
  if $PY -m accelscan.arxiv_scan --yymm "$YYMM_RANGE" --max-workers "$(nproc)" $RV_ARGS \
      2>&1 | tee -a "/var/log/arxiv_scan_${YYMM_RANGE}.log"; then
    echo "stage 1 complete for $YYMM_RANGE; outputs are on MSI S3 under accelscan/arxiv/"
    exit 0
  fi
  echo "pass $attempt left failed tars; retrying those without a .done marker" >&2
done
echo "stage 1 INCOMPLETE for $YYMM_RANGE after 3 passes; relaunch the same range" >&2
exit 1
# shutdown -h now   # uncomment for fire-and-forget spot instances
