#!/usr/bin/env bash
set -euo pipefail

# Archive a checkpoint directory from server 32 to server 163 (9.7 TB storage)
# and optionally prune intermediate gen_*.pt / *_rejected.pt on 32 to save /data1 space.
#
# Usage:
#   bash ai-training/archive_to_163.sh <ckpt_subdir_name> [--prune]
# Example:
#   bash ai-training/archive_to_163.sh 3p_p1_2_hlgauss --prune

if [ $# -lt 1 ]; then
  echo "Usage: $0 <ckpt_subdir_name> [--prune]"
  exit 1
fi

NAME="$1"
PRUNE="${2:-}"
LOCAL_DIR="/data1/ysy/agot/swords-and-ravens/agot-bg-game-server/ai-training/checkpoints/${NAME}"
REMOTE_DIR="/data1/ysy/agot/archives/checkpoints/${NAME}"

if [ ! -d "$LOCAL_DIR" ]; then
  echo "Error: local directory not found: $LOCAL_DIR"
  exit 1
fi

echo "[Archive] Syncing ${LOCAL_DIR} -> s163:${REMOTE_DIR} ..."
ssh -o BatchMode=yes s163 "mkdir -p '${REMOTE_DIR}'"
scp -r -q "${LOCAL_DIR}/." "s163:${REMOTE_DIR}/"
echo "[Archive] Upload complete."

if [ "$PRUNE" = "--prune" ]; then
  echo "[Archive] Pruning intermediate gen_*.pt and *_rejected.pt on 32 (keeping champion.pt, best.pt, latest.pt, metrics.csv, eval_*.json)..."
  find "$LOCAL_DIR" -maxdepth 1 -type f \( -name 'gen_*.pt' -o -name '*_rejected.pt' \) -delete
  du -sh "$LOCAL_DIR"
fi
