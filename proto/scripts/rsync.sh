#!/usr/bin/env bash
# Rsync the source of truth to a build/run host (first argument)
# and stamp the git hash of the local tree (the remote carries no .git).
set -euo pipefail
HOST="${1:?usage: rsync.sh <host>}"
cd "$(dirname "$0")/../.."
HASH=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain -- proto include src CMakeLists.txt | wc -l | tr -d ' ')
rsync -a \
  --exclude='.git/' --exclude='build/' --exclude='paper/' --exclude='datasets/' \
  --exclude='/third_party/' --exclude='.zcode/' --exclude='.agents/' \
  --exclude='venv/' --exclude='.DS_Store' --exclude='/results/' \
  ./ "$HOST":~/app/p2rag-impl/
printf '%s dirty_entries=%s\n' "$HASH" "$DIRTY" | ssh "$HOST" 'cat > ~/app/p2rag-impl/GIT_HASH'
echo "rsynced to $HOST:~/app/p2rag-impl/ at $HASH (dirty: $DIRTY)"
