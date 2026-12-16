#!/usr/bin/env bash
# A monthly cost budget with e-mail alerts at 50%, 80% and 100% (docs/azure.md, step 2). Run on your Mac after
# `az login`. The e-mail address is passed to Azure only (not written to any file).
#
#   bash cluster/azure/budget.sh --subscription "<name or id>" --amount 200 --email you@example.edu
# One budget per subscription (each credit is its own subscription; they cannot be pooled).
# Alerts do not stop anything by themselves: deallocate (az vm deallocate) or delete the resource group when one
# arrives. Azure evaluates costs a few times a day, so an alert can lag spending by hours.
set -euo pipefail
AMOUNT=200 EMAIL="" NAME=polyai-budget SUBSCRIPTION=""
while [ $# -gt 0 ]; do
    case "$1" in --subscription) SUBSCRIPTION="$2"; shift 2;; --amount) AMOUNT="$2"; shift 2;; --email) EMAIL="$2"; shift 2;; --name) NAME="$2"; shift 2;;
        *) echo "unknown option $1" >&2; exit 2;; esac
done
[ -n "$EMAIL" ] || { echo "give --email" >&2; exit 2; }
SUB=$(az account show ${SUBSCRIPTION:+--subscription "$SUBSCRIPTION"} --query id -o tsv)
START=$(date -u +%Y-%m-01)
END=$(date -u -v+1y +%Y-%m-01 2>/dev/null || date -u -d "+1 year" +%Y-%m-01)
notif() { printf '"actual_%s": {"enabled": true, "operator": "GreaterThanOrEqualTo", "threshold": %s, "contactEmails": ["%s"], "thresholdType": "Actual"}' "$1" "$1" "$EMAIL"; }
BODY=$(cat <<JSON
{"properties": {"category": "Cost", "amount": $AMOUNT, "timeGrain": "Monthly",
  "timePeriod": {"startDate": "${START}T00:00:00Z", "endDate": "${END}T00:00:00Z"},
  "notifications": {$(notif 50), $(notif 80), $(notif 100)}}}
JSON
)
az rest --method put \
    --url "https://management.azure.com/subscriptions/$SUB/providers/Microsoft.Consumption/budgets/$NAME?api-version=2023-05-01" \
    --body "$BODY" --output none
echo "budget $NAME: \$$AMOUNT per month, e-mails at 50/80/100%"
echo "Spending so far: az consumption usage list --subscription $SUB --start-date $START --end-date $(date -u +%F) --query \"sum([].pretaxCost)\""
