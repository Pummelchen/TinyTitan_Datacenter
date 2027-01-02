#!/usr/bin/env bash
# DHT-backup / BUG-12 — automated rsync backup of DraftHeadLab data, reports, docs,
# eval sets, AND large gitignored binary/JSONL capture artifacts (local + node1:~/Downloads/TTDD/DraftHeadLab/capture).
#
# RPO <= 1 week (wiki §10 / IT audit §22-D); safe for nightly orchestrator invocation.
# Default `DHT_BACKUP_DEST`: `$HOME/Backups/TTDD_DraftHeadLab` on MacBook.
#
# Usage:
#   ./tools/backup.sh [--dry-run] [--pull-node1]
#   DHT_BACKUP_DEST=/Volumes/Backup/TTDD ./tools/backup.sh --pull-node1
set -euo pipefail

LAB_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${DHT_BACKUP_DEST:-$HOME/Backups/TTDD_DraftHeadLab}"
NODE1_HOST="${DHT_NODE1_HOST:-node1}"
NODE1_LAB="${DHT_NODE1_LAB:-/Users/node1/Downloads/TTDD/DraftHeadLab}"

DRY_RUN=0
PULL_NODE1=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --pull-node1) PULL_NODE1=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

RSYNC_ARGS=(-av --delete --exclude='.venv/' --exclude='.git/' --exclude='__pycache__/')
if [[ "$DRY_RUN" == "1" ]]; then
  RSYNC_ARGS+=(--dry-run)
fi

STAMP="$(date +%Y-%m-%d)"
SNAP_DIR="$DEST/$STAMP"
mkdir -p "$SNAP_DIR"

echo "[backup] backing up MacBook DraftHeadLab -> $SNAP_DIR"
for sub in data reports docs eval patches templates; do
  if [[ -d "$LAB_ROOT/$sub" ]]; then
    mkdir -p "$SNAP_DIR/$sub"
    rsync "${RSYNC_ARGS[@]}" "$LAB_ROOT/$sub/" "$SNAP_DIR/$sub/"
  fi
done

if [[ -d "$LAB_ROOT/capture" ]]; then
  mkdir -p "$SNAP_DIR/capture_local"
  rsync "${RSYNC_ARGS[@]}" "$LAB_ROOT/capture/" "$SNAP_DIR/capture_local/"
fi

if [[ "$PULL_NODE1" == "1" ]]; then
  echo "[backup] pulling node1 capture & report artifacts ($NODE1_HOST:$NODE1_LAB) -> $SNAP_DIR/node1"
  mkdir -p "$SNAP_DIR/node1/capture" "$SNAP_DIR/node1/reports"
  rsync "${RSYNC_ARGS[@]}" -e "ssh -o BatchMode=yes -o ConnectTimeout=8" \
    "${NODE1_HOST}:${NODE1_LAB}/capture/" "$SNAP_DIR/node1/capture/" || true
  rsync "${RSYNC_ARGS[@]}" -e "ssh -o BatchMode=yes -o ConnectTimeout=8" \
    "${NODE1_HOST}:${NODE1_LAB}/reports/" "$SNAP_DIR/node1/reports/" || true
fi

ln -sfn "$SNAP_DIR" "$DEST/latest"
echo "[backup] complete -> $SNAP_DIR (latest symlink updated)"
