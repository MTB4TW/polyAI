#!/usr/bin/env bash
# ==============================================================================
# Launch ONE EC2 instance for the overnight f3 speed work (bit-identical games, 1.5x s/turn target), with its money guards
# installed by user-data before anything else runs:
#   - InstanceInitiatedShutdownBehavior=terminate, so every guard's `shutdown -h` deletes the instance and its disk;
#   - a hard deadline: `shutdown -h` at DEADLINE (UTC), scheduled at first boot;
#   - a cost cap: a root loop that shuts down when hours-since-boot x PRICE_CAP reaches CAP_USD;
#   - Spot (default) with MaxPrice=PRICE_CAP and interruption behaviour terminate; or MARKET=ondemand.
# Everything is tagged project=polyai-kevin. Run on the Mac:
#
#   AWS_PROFILE=polyai-kevin TYPE=c7a.8xlarge PRICE_CAP=0.80 CAP_USD=12 DEADLINE=2026-12-03T20:15:00Z \
#       NAME=speed1 bash cluster/aws_overnight/launch.sh
#
# Prints the instance id and public IP. Then: bash cluster/cloud/push_code.sh ubuntu@IP (SSH key below).
# ==============================================================================
set -euo pipefail
AWS="${AWS:-$HOME/.local/bin/aws}"
REGION="${REGION:-us-east-1}"
TYPE="${TYPE:?instance type}"
PRICE_CAP="${PRICE_CAP:?max USD per hour: Spot MaxPrice, and the rate the cost cap assumes}"
CAP_USD="${CAP_USD:?the cost cap of this instance in USD}"
DEADLINE="${DEADLINE:?absolute UTC deadline, e.g. 2026-12-03T20:15:00Z}"
NAME="${NAME:?name tag}"
MARKET="${MARKET:-spot}"
DISK_GB="${DISK_GB:-60}"
KEY_NAME="${KEY_NAME:-polyai-kevin-aws}"
KEY_FILE="${KEY_FILE:-$HOME/.ssh/polyai-kevin-aws.pem}"
SG_NAME="${SG_NAME:-polyai-kevin-ssh}"
export AWS_DEFAULT_REGION="$REGION"

DEADLINE_EPOCH=$(python3 -c "import datetime,sys;print(int(datetime.datetime.fromisoformat(sys.argv[1].replace('Z','+00:00')).timestamp()))" "$DEADLINE")
NOW=$(date -u +%s)
[ "$DEADLINE_EPOCH" -gt $((NOW + 1800)) ] || { echo "deadline is less than 30 minutes away; not launching"; exit 1; }
python3 - "$PRICE_CAP" "$CAP_USD" <<'EOF'
import sys
p, c = float(sys.argv[1]), float(sys.argv[2])
assert 0 < p <= 3.0, f"PRICE_CAP {p} out of range"
assert 0 < c <= 40.0, f"CAP_USD {c} out of range (per-instance cap; the mission ceiling is 100 USD in total)"
print(f"cost cap: {c} USD = {c / p:.1f} h at {p} USD/h")
EOF

# Key pair and security group (SSH from this Mac's public IP only), created once.
if ! "$AWS" ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
    umask 077
    "$AWS" ec2 create-key-pair --key-name "$KEY_NAME" --key-type ed25519 --query KeyMaterial --output text > "$KEY_FILE"
    chmod 600 "$KEY_FILE"
    echo "created key pair $KEY_NAME -> $KEY_FILE"
fi
MYIP=$(curl -s https://checkip.amazonaws.com | tr -d '[:space:]')
SG_ID=$("$AWS" ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
if [ -z "$SG_ID" ] || [ "$SG_ID" = "None" ]; then
    SG_ID=$("$AWS" ec2 create-security-group --group-name "$SG_NAME" --description "polyai-kevin SSH from one IP" \
        --tag-specifications "ResourceType=security-group,Tags=[{Key=project,Value=polyai-kevin}]" --query GroupId --output text)
fi
"$AWS" ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 22 --cidr "$MYIP/32" >/dev/null 2>&1 || true

AMI="${AMI:-}"
[ -n "$AMI" ] || AMI=$("$AWS" ssm get-parameter --name /aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id \
    --query Parameter.Value --output text)

USER_DATA=$(mktemp)
cat > "$USER_DATA" <<EOF
#!/bin/bash
# Money guards first: nothing else runs before these are in place.
set -u
DEADLINE_EPOCH=$DEADLINE_EPOCH
PRICE_CAP=$PRICE_CAP
CAP_USD=$CAP_USD
echo "\$DEADLINE_EPOCH \$PRICE_CAP \$CAP_USD" > /etc/polyai-guard
MINS=\$(( (DEADLINE_EPOCH - \$(date -u +%s)) / 60 ))
[ "\$MINS" -lt 1 ] && MINS=1
shutdown -h +\$MINS "polyai deadline"
cat > /usr/local/sbin/polyai-cost-guard <<'GUARD'
#!/bin/bash
read DEADLINE_EPOCH PRICE_CAP CAP_USD < /etc/polyai-guard
while true; do
    UP=\$(cut -d' ' -f1 /proc/uptime)
    if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) / 3600 * float(sys.argv[2]) >= float(sys.argv[3]) else 1)" "\$UP" "\$PRICE_CAP" "\$CAP_USD"; then
        logger "polyai cost guard: cap \$CAP_USD reached"; shutdown -h now "polyai cost cap"
    fi
    [ "\$(date -u +%s)" -ge "\$DEADLINE_EPOCH" ] && shutdown -h now "polyai deadline"
    sleep 60
done
GUARD
chmod 755 /usr/local/sbin/polyai-cost-guard
cat > /etc/systemd/system/polyai-cost-guard.service <<'UNIT'
[Unit]
Description=polyai cost and deadline guard
[Service]
ExecStart=/usr/local/sbin/polyai-cost-guard
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now polyai-cost-guard.service
echo "guards installed: deadline epoch \$DEADLINE_EPOCH, cap \$CAP_USD USD at \$PRICE_CAP/h" > /var/log/polyai-guard.log
EOF

MARKET_ARGS=()
if [ "$MARKET" = "spot" ]; then
    MARKET_ARGS=(--instance-market-options "MarketType=spot,SpotOptions={MaxPrice=$PRICE_CAP,SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}")
fi
TAGS="{Key=project,Value=polyai-kevin},{Key=Name,Value=polyai-kevin-$NAME},{Key=polyai-deadline,Value=$DEADLINE}"
IID=$("$AWS" ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name "$KEY_NAME" \
    --security-group-ids "$SG_ID" "${MARKET_ARGS[@]}" \
    --instance-initiated-shutdown-behavior terminate \
    --metadata-options HttpTokens=required,HttpEndpoint=enabled \
    --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=true}" \
    --tag-specifications "ResourceType=instance,Tags=[$TAGS]" "ResourceType=volume,Tags=[$TAGS]" \
    --user-data "file://$USER_DATA" --count 1 --query 'Instances[0].InstanceId' --output text)
rm -f "$USER_DATA"
echo "launched $IID ($TYPE, $MARKET, cap $CAP_USD USD, deadline $DEADLINE)"
"$AWS" ec2 wait instance-running --instance-ids "$IID"
IP=$("$AWS" ec2 describe-instances --instance-ids "$IID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "IP $IP   ssh -i $KEY_FILE ubuntu@$IP"
