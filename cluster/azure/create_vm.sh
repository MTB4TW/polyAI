#!/usr/bin/env bash
# ==============================================================================
# Create the training VM with the az CLI (docs/azure.md). Run on your Mac after `az login`. This creates billable
# resources: a resource group, a VM, its disk and a public IP. --dry-run prints the commands instead.
#
#   bash cluster/azure/create_vm.sh --subscription "<name or id>" --spot              # default size and region
#   bash cluster/azure/create_vm.sh --subscription "<id>" --size Standard_D16as_v5 --region eastus --no-spot  # CPU only
#
# Options (defaults in brackets):
#   --subscription [the az CLI's default]  --name [polyai-train]  --resource-group [polyai-rg]  --region [westus2]
#   --size [Standard_NC36ds_xl_RTXPRO6000BSE_v6: 36 vCPUs and a share of an RTX PRO 6000; docs/final-runs.md]  --spot | --no-spot [--spot]  --max-price [-1 = up to the on-demand price]
#   --disk-gb [256]  --ssh-key [~/.ssh/id_ed25519.pub, else id_rsa.pub]  --image [auto]
#   --no-identity      do not give the VM a managed identity (then finish.sh cannot deallocate it itself)
#   --dry-run
# The image (auto): GPU sizes get Microsoft's Ubuntu 22.04 HPC image (NVIDIA driver and CUDA installed); other
# sizes get Ubuntu 22.04 LTS. Spot VMs use eviction policy Deallocate: the disk and its checkpoints stay, and
# `az vm start` (or keep_running.sh) brings the VM back; launch.sh then resumes training at boot.
# ==============================================================================
set -euo pipefail
NAME=polyai-train RG=polyai-rg REGION=westus2 SIZE=Standard_NC36ds_xl_RTXPRO6000BSE_v6 SPOT=1 SUB="" MAX_PRICE=-1 DISK_GB=256
IMAGE=auto IDENTITY=1 DRY=0
SSH_KEY="$HOME/.ssh/id_ed25519.pub"; [ -f "$SSH_KEY" ] || SSH_KEY="$HOME/.ssh/id_rsa.pub"
while [ $# -gt 0 ]; do
    case "$1" in
        --subscription) SUB="$2"; shift 2;;
        --name) NAME="$2"; shift 2;;
        --resource-group) RG="$2"; shift 2;;
        --region) REGION="$2"; shift 2;;
        --size) SIZE="$2"; shift 2;;
        --spot) SPOT=1; shift;;
        --no-spot) SPOT=0; shift;;
        --max-price) MAX_PRICE="$2"; shift 2;;
        --disk-gb) DISK_GB="$2"; shift 2;;
        --ssh-key) SSH_KEY="$2"; shift 2;;
        --image) IMAGE="$2"; shift 2;;
        --no-identity) IDENTITY=0; shift;;
        --dry-run) DRY=1; shift;;
        -h|--help) sed -n 2,20p "$0"; exit 0;;
        *) echo "unknown option $1" >&2; exit 2;;
    esac
done
[ -f "$SSH_KEY" ] || { echo "no SSH public key at $SSH_KEY (ssh-keygen -t ed25519)" >&2; exit 1; }
if [ "$IMAGE" = "auto" ]; then
    case "$SIZE" in
        Standard_N*) IMAGE="microsoft-dsvm:ubuntu-hpc:2204:latest";;
        *) IMAGE="Canonical:0001-com-ubuntu-server-jammy:22_04-lts-gen2:latest";;
    esac
fi
run() { echo "+ $*"; [ "$DRY" = "1" ] || "$@"; }
SUBARGS=(); [ -n "$SUB" ] && SUBARGS=(--subscription "$SUB")

if [ "$DRY" = "0" ]; then
    az account show ${SUBARGS[@]+"${SUBARGS[@]}"} --query "{subscription:name, id:id, offer:user.type}" -o table
    # Quota check (docs/azure.md "Quota"): the VM family's vCPUs, or the regional Spot vCPUs for --spot.
    echo "Quota in $REGION (current / limit):"
    az vm list-usage ${SUBARGS[@]+"${SUBARGS[@]}"} --location "$REGION" -o tsv --query "[].[name.localizedValue, currentValue, limit]" \
        | grep -Ei "Total Regional|Spot|Low-priority|Standard $(echo "$SIZE" | sed -E 's/^Standard_([A-Z]+).*/\1/')" || true
fi

run az group create ${SUBARGS[@]+"${SUBARGS[@]}"} --name "$RG" --location "$REGION" --output none
ARGS=(--resource-group "$RG" --name "$NAME" --location "$REGION" --size "$SIZE" --image "$IMAGE"
      --admin-username azureuser --ssh-key-values "$SSH_KEY" --os-disk-size-gb "$DISK_GB" --storage-sku Premium_LRS
      --public-ip-sku Standard --nsg-rule SSH --output table)
if [ "$SPOT" = "1" ]; then
    ARGS+=(--priority Spot --eviction-policy Deallocate --max-price "$MAX_PRICE")
fi
if [ "$IDENTITY" = "1" ]; then
    # Lets finish.sh deallocate this VM and tag it when the run is done; no key or password is stored anywhere.
    RG_ID=$( [ "$DRY" = "1" ] && echo "/subscriptions/<id>/resourceGroups/$RG" || az group show ${SUBARGS[@]+"${SUBARGS[@]}"} -n "$RG" --query id -o tsv)
    ARGS+=(--assign-identity "[system]" --role "Virtual Machine Contributor" --scope "$RG_ID")
fi
run az vm create ${SUBARGS[@]+"${SUBARGS[@]}"} "${ARGS[@]}"
# Optional backstop, e.g. AUTO_SHUTDOWN_UTC=0700: Azure deallocates the VM every day at that time (a long run then
# waits until you start the VM again; launch.sh resumes it). Off by default; the budget alert and finish.sh's
# AUTO_DEALLOCATE are the usual guards.
if [ -n "${AUTO_SHUTDOWN_UTC:-}" ]; then
    run az vm auto-shutdown ${SUBARGS[@]+"${SUBARGS[@]}"} --resource-group "$RG" --name "$NAME" --time "$AUTO_SHUTDOWN_UTC" --output none
fi
if [ "$DRY" = "0" ]; then
    IP=$(az vm show ${SUBARGS[@]+"${SUBARGS[@]}"} -d -g "$RG" -n "$NAME" --query publicIps -o tsv)
    echo
    echo "VM ready: ssh -A azureuser@$IP"
    echo "Next (docs/final-runs.md): bash cluster/cloud/push_code.sh azureuser@$IP"
    echo "If nvidia-smi fails on the VM: az vm extension set ${SUB:+--subscription \"$SUB\" }-g $RG --vm-name $NAME --name NvidiaGpuDriverLinux --publisher Microsoft.HpcCompute"
fi
