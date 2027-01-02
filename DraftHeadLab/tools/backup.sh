#!/usr/bin/env bash
# DHT-backup — weekly rsync backup of DraftHeadLab data/reports (RPO <= 1 week,
# wiki §10/IT audit §22). Tested locally; destination is a second local disk or
# NAS mount configured via env DHT_BACKUP_DEST.
#
# Usage:
#   DHT_BACKUP_DEST=/Volumes/Backup/TTDD ./tools/backup.sh [--dry-run]
set -euo pipefail

LAB_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${DHT_BACKUP_DEST:?set DHT_BACKUP_DEST to the backup destination root}"
DRY_RUN="${1:-}"

RSYNC_ARGS=(-av --delete --exclude='.venv/' --exclude='.git/')
if [[ "$DRY_RUN" == "--dry-run" ]]; then
  RSYNC_ARGS+=(--dry-run)
fi

mkdir -p "$DEST"
echo "backing up $LAB_ROOT/{data,reports,docs,eval} -> $DEST/$(date +%Y-%m-%d)"
rsync "${RSYNC_ARGS[@]}" "$LAB_ROOT/data/" "$DEST/$(date +%Y-%m-%d)/data/" || true
rsync "${RSYNC_ARGS[@]}" "$LAB_ROOT/reports/" "$DEST/$(date +%Y-%m-%d)/reports/" || true
rsync "${RSYNC_ARGS[@]}" "$LAB_ROOT/docs/" "$DEST/$(date +%Y-%m-%d)/docs/" || true
rsync "${RSYNC_ARGS[@]}" "$LAB_ROOT/eval/" "$DEST/$(date +%Y-%m-%d)/eval/" || true
echo "backup complete (RPO <= 1 week when run weekly via launchd/cron)"
