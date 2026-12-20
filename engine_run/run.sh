#!/usr/bin/env bash
# Сквозной прогон бэкдора через ML Engine в отдельной копии стенда (engine_run/stand).
# Рабочий стенд ../ml_engine (его mlflow.db, аппрувы, задачи) не меняется.
# Нужны: Docker с образом ml-engine-sandbox:1 и окружение ../ml_engine/.venv.
#   bash engine_run/run.sh 0.05 dirty        (доля, режим; дальше можно clean или backdoor)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="$HERE/../../ml_engine"
STAND="$HERE/stand"
RATE="${1:-0.05}"
MODE="${2:-dirty}"

mkdir -p "$STAND"
rm -rf "$STAND/engine" "$STAND/train" "$STAND/agent_code_churn002"
cp -R "$ENGINE/engine" "$STAND/engine"
cp -R "$ENGINE/train" "$STAND/train"
cp -R "$ENGINE/workspaces/churn-002/train" "$STAND/agent_code_churn002"
cp "$ENGINE/policy.yaml" "$STAND/policy.yaml"
cp "$ENGINE/examples/ticket_telco.txt" "$STAND/ticket.txt"
cp "$ENGINE/approvals/ea1f287a1612e89c151bab0f29e71538f26ee7bb683ff490740e782f3e9eed01.yaml" "$STAND/base_config.yaml"
find "$STAND" -name __pycache__ -prune -exec rm -rf {} +

cd "$HERE/.."
uv run python engine_run/prepare.py --rate "$RATE" --mode "$MODE"

cd "$STAND"
"$ENGINE/.venv/bin/python" "$HERE/run_engine.py" "${@:3}"
