#!/usr/bin/env bash
# Swap the model served by the mlops-vllm Container App.
#
# Usage: ./scripts/swap_model.sh <model_id> [max_model_len]
# Example: ./scripts/swap_model.sh Qwen/Qwen2.5-7B-Instruct-AWQ 4096
#
# Side effects:
#   * Edits ~/Desktop/mlops-azure-demo/infra/containerapp.yaml (model arg + max-model-len)
#   * Re-applies the YAML
#   * Force min_replicas=1 to warm
#   * Polls revision until Healthy
#   * Smoke-tests with one chat completion
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <model_id> [max_model_len]" >&2
  exit 2
fi

MODEL="$1"
MML="${2:-4096}"
RG="mlops-azure-demo-rg"
APP="mlops-vllm"
YAML="$HOME/Desktop/mlops-azure-demo/infra/containerapp.yaml"

echo "==> [1/5] Editing $YAML — model=$MODEL  max_model_len=$MML"
python3 - <<PYEDIT
import re, sys
path = "$YAML"
t = open(path).read()
# Replace first arg (the model), the --max-model-len arg, and the merge_system_into_user
# (we don't change the latter — judge runner sets it via CLI).
t = re.sub(r'(\n        args:\n          - )[^\n]+', r'\g<1>$MODEL', t, count=1)
t = re.sub(r'(- --max-model-len\n          - ")[^"]+(")', r'\g<1>$MML\g<2>', t, count=1)
open(path, "w").write(t)
print("  YAML updated.")
PYEDIT

echo "==> [2/5] Apply YAML"
az containerapp update --name "$APP" --resource-group "$RG" --yaml "$YAML" --output none

echo "==> [3/5] Force min_replicas=1 (warm) + zombie-kill old revisions"
az containerapp update --name "$APP" --resource-group "$RG" --min-replicas 1 --output none

LATEST=$(az containerapp revision list --name "$APP" --resource-group "$RG" \
  --query "sort_by([?properties.active], &properties.createdTime)[-1].name" -o tsv)
echo "  Latest revision: $LATEST"

az containerapp revision list --name "$APP" --resource-group "$RG" \
  --query "[?properties.active && name != '$LATEST'].name" -o tsv | while read -r rev; do
    if [[ -n "$rev" ]]; then
      echo "    Deactivating older revision: $rev"
      az containerapp revision deactivate --name "$APP" --resource-group "$RG" \
        --revision "$rev" --output none || true
    fi
  done

echo "==> [4/5] Poll until Healthy"
until [ "$(az containerapp revision show -n "$APP" -g "$RG" --revision "$LATEST" --query properties.healthState -o tsv 2>/dev/null)" = "Healthy" ]; do
  ST=$(az containerapp revision show -n "$APP" -g "$RG" --revision "$LATEST" \
    --query "{r:properties.replicas, h:properties.healthState, s:properties.runningState}" -o tsv 2>&1 | tr '\n' ' ')
  echo "  [$(date +%H:%M:%S)] $LATEST: $ST"
  sleep 30
done
echo "  [$(date +%H:%M:%S)] HEALTHY"

echo "==> [5/5] Smoke test (single chat completion)"
URL="https://$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)/v1"
curl -sS --max-time 240 "$URL/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with just: ok\"}],\"max_tokens\":10,\"temperature\":0}" \
  -o /tmp/swap_smoke.json -w "HTTP %{http_code} in %{time_total}s\n"
echo "  Response head:"
head -c 400 /tmp/swap_smoke.json
echo ""
echo "Done. Endpoint URL: $URL"
