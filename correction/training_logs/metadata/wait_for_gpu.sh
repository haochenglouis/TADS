#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$run"
echo "$(date -Is) waiting for GPU 4,5,6,7"
while true; do
    busy=$(nvidia-smi -i 4,5,6,7 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' | wc -l)
    if [ "$busy" -eq 0 ]; then
        echo "$(date -Is) GPUs free, starting seed queue"
        exec bash "$run/launch_seeds.sh"
    fi
    echo "$(date -Is) GPUs busy, compute processes=$busy"
    sleep 60
done
