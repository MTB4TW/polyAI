#!/usr/bin/env bash
# Linux pay-as-you-go and Spot prices of a VM size from Azure's public retail price API (no login needed).
#   bash cluster/azure/price.sh Standard_NC24ads_A100_v4 [eastus]
set -euo pipefail
SKU="${1:?usage: $0 VM_SIZE [region]}" REGION="${2:-westus2}"
curl -s -G "https://prices.azure.com/api/retail/prices" \
    --data-urlencode "\$filter=armRegionName eq '$REGION' and armSkuName eq '$SKU' and priceType eq 'Consumption'" \
  | python3 -c "
import json, sys
items = [i for i in json.load(sys.stdin)['Items'] if 'Windows' not in i['productName']]
for i in sorted(items, key=lambda i: i['retailPrice']):
    print(f\"{i['skuName']:45s} {i['retailPrice']:8.3f} {i['currencyCode']}/h  ({i['productName']})\")
if not items: print('no Linux prices found for $SKU in $REGION')"
