#!/usr/bin/env bash
# Gracefully stop the STBLarge Docker container, archive logs, and remove container.
# Keeps host ~/.cache/stblarge (calib.json, cache-manifest.json, prefixes, slots) intact.

set -euo pipefail

# shellcheck source=docker/config.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/docker/config.sh"
load_env
validate_common

if [[ "${STOP_LOCK_HELD:-0}" != "1" ]]; then
  mkdir -p "$STATE_DIR" "$LOG_DIR"
  exec 8>"$STATE_DIR/start.lock"
  flock -n 8 || die "another start.sh / stop.sh operation is already in progress ($STATE_DIR/start.lock)"
else
  mkdir -p "$LOG_DIR"
fi

if ! docker inspect "$STBL_CONTAINER" >/dev/null 2>&1; then
  info "container $STBL_CONTAINER does not exist; nothing to stop"
  exit 0
fi

# Ownership gate: never stop/remove an unrelated container that happens to share the name
owner_label="$(docker inspect -f '{{index .Config.Labels "stblarge.recipe"}}' "$STBL_CONTAINER" 2>/dev/null || true)"
if [[ "$owner_label" != "$RECIPE_LABEL" ]]; then
  die "container '$STBL_CONTAINER' is not owned by $RECIPE_LABEL (label='$owner_label'); refusing to stop it"
fi

running="$(docker inspect -f '{{.State.Running}}' "$STBL_CONTAINER" 2>/dev/null || echo false)"
if [[ "$running" == "true" ]]; then
  info "gracefully stopping $STBL_CONTAINER (timeout=${STOP_TIMEOUT}s so cache-manifest & prefixes flush cleanly)..."
  docker stop -t "$STOP_TIMEOUT" "$STBL_CONTAINER" >/dev/null || true

  still_running="$(docker inspect -f '{{.State.Running}}' "$STBL_CONTAINER" 2>/dev/null || echo false)"
  if [[ "$still_running" == "true" ]]; then
    warn "$STBL_CONTAINER did not exit within ${STOP_TIMEOUT}s; escalating to docker kill"
    docker kill "$STBL_CONTAINER" >/dev/null || true
    sleep 2
    still_running="$(docker inspect -f '{{.State.Running}}' "$STBL_CONTAINER" 2>/dev/null || echo false)"
    if [[ "$still_running" == "true" ]]; then
      die "$STBL_CONTAINER is STILL running after docker kill (possible GB10 GPU wedge — inspect nvidia-smi / reload nvidia_uvm before restarting)"
    fi
  fi
  info "stopped $STBL_CONTAINER"
else
  info "container $STBL_CONTAINER is already stopped"
fi

# Archive logs + inspect metadata before removing the container
ts="$(date -u +%Y%m%dT%H%M%SZ)"
tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/stblarge-log.XXXXXX")"
trap 'rm -rf "$tmp_dir"' EXIT

docker logs --timestamps "$STBL_CONTAINER" >"$tmp_dir/container.log" 2>&1 || true
docker inspect "$STBL_CONTAINER" >"$tmp_dir/inspect.json" 2>&1 || true
archive="$LOG_DIR/${STBL_CONTAINER}-${ts}.tar.gz"
tar -czf "$archive" -C "$tmp_dir" container.log inspect.json
info "archived logs: $archive"

# Prune archived logs by total size (LOG_MAX_MB), always keeping the newest archive.
python3 - "$LOG_DIR" "$LOG_MAX_MB" "$STBL_CONTAINER" <<'PY'
import glob, os, sys

log_dir, max_mb, prefix = sys.argv[1], int(sys.argv[2]), sys.argv[3]
max_bytes = max_mb * 1024 * 1024
files = sorted(
    glob.glob(os.path.join(log_dir, f"{prefix}-*.tar.gz")),
    key=lambda p: (os.path.getmtime(p), p),
    reverse=True,
)
total = 0
for idx, path in enumerate(files):
    sz = os.path.getsize(path)
    if idx == 0:
        total += sz
        continue
    if total + sz > max_bytes:
        try:
            os.remove(path)
        except OSError:
            pass
    else:
        total += sz
PY

docker rm "$STBL_CONTAINER" >/dev/null
info "removed container $STBL_CONTAINER (host cache preserved at $STBL_CACHE_DIR)"
