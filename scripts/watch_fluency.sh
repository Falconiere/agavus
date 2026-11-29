#!/bin/bash
# Watch the agavus-fluency GPU Brasil box. Re-fetches the live connection each run
# (IP/port change on wake). The API key stays in the fish env, never printed.
#
# Usage:
#   watch_fluency.sh                 # tail the training log (train_full.log)
#   watch_fluency.sh train_test.log  # tail a specific log file
#   watch_fluency.sh gpu             # live nvidia-smi
#   watch_fluency.sh disk            # persistent-disk sync log
#   watch_fluency.sh load            # host load + GPU util/memory
#   watch_fluency.sh snap            # one-shot: last 20 log lines + GPU + load (no follow)
#
# Ctrl+C / closing the panel only detaches; the tmux session and training keep running
# on the box. Reattach by running the script again (tmux new -A attaches if present).
set -euo pipefail

MODE="${1:-train_full.log}"
INSTANCE="name:agavus-fluency"

CONN=$(fish -ic "printf 'Authorization: Bearer %s' \$GPUBRASIL_API_KEY | curl -fsS -H @- 'https://gpubrasil.com.br/api/instances/$INSTANCE'" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); r=r.get("data") or r.get("instance") or r; c=r["connection"]; print(c["ip"], c["port"], c["user"])')
read -r IP PORT USER <<< "$CONN"
echo "connecting to $USER@$IP:$PORT ..." >&2
SSH=(ssh -i "$HOME/.ssh/gpu_macmini" -o IdentitiesOnly=yes -o BatchMode=yes
     -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25 -p "$PORT" "$USER@$IP")

case "$MODE" in
  gpu)  REMOTE='tmux new-session -A -s gpu "watch -n2 nvidia-smi"' ;;
  disk) REMOTE='tmux new-session -A -s disk "tail -f /var/log/gpubr-disk.log"' ;;
  load) REMOTE='tmux new-session -A -s load "watch -n2 cat /proc/loadavg"' ;;
  snap) REMOTE='tail -n 20 /workspace/local/fluency/train_full.log; echo GPU:$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader); echo load:$(cat /proc/loadavg)' ;;
  *)    REMOTE="tmux new-session -A -s watch \"tail -f /workspace/local/fluency/$MODE\"" ;;
esac
# Follow-modes attach to a persistent tmux session ON the box (tmux new -A: attach if
# present, create if not), so they survive disconnects. snap is a one-shot (no tmux).
# Detach a tmux session with Ctrl-b then d — it keeps running on the box.
if [ "$MODE" = "snap" ]; then
  "${SSH[@]}" "$REMOTE"
else
  "${SSH[@]}" -t "$REMOTE"
fi
