#!/usr/bin/env bash
# Deallocate this VM once the training run (run_once.sh, with its own finish step) and the fair-search
# evaluations (fair/run.sh) have both exited. The disk and its results stay. touch ~/polyai-keep-vm to cancel.
# A later job can be queued by writing fair/next.sh: it runs before the deallocation.
alive() { pgrep -f "$1" >/dev/null; }
while alive "cluster/cloud/run_once.sh" || alive "bash fair/run.sh"; do sleep 120; done
echo "training and evaluations done at $(date -u +%FT%TZ)"
cd "$HOME/polyAI-search"
if [ -x fair/next.sh ]; then echo "running fair/next.sh"; bash fair/next.sh > fair/next.log 2>&1; echo "next.sh exited $? at $(date -u +%FT%TZ)"; fi
sleep 600
if [ -f "$HOME/polyai-keep-vm" ]; then echo "~/polyai-keep-vm exists: not deallocating"; exit 0; fi
VM_ID=$(curl -s -H Metadata:true "http://169.254.169.254/metadata/instance/compute/resourceId?api-version=2021-02-01&format=text")
az login --identity >/dev/null && az vm deallocate --ids "$VM_ID" --no-wait && echo "deallocation requested at $(date -u +%FT%TZ)"
