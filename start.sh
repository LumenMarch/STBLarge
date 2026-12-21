#!/usr/bin/env bash
# Start, build, restart, or inspect the STBLarge Docker server on DGX Spark.
# Usage:
#   ./start.sh              Build if needed, start server, wait for /health, smoke test
#   ./start.sh restart      Validate config, gracefully stop, then start
#   ./start.sh build        Build (or rebuild with REBUILD=1) image only
#   ./start.sh status       Show container state, health, models, and UMA headroom
#   ./start.sh logs         Follow container logs
#
# Env toggles: DRY_RUN=1 | PREPARE=0 | REBUILD=1 | MEM_CHECK=0 | SMOKE_TEST=0

set -euo pipefail

# shellcheck source=docker/config.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/docker/config.sh"
load_env

ACTION="${1:-start}"
DRY_RUN="${DRY_RUN:-0}"
PREPARE="${PREPARE:-1}"
REBUILD="${REBUILD:-0}"

case "$ACTION" in
  start|restart|build|status|logs|-h|--help) ;;
  *) die "unknown action '$ACTION' (expected: start | restart | build | status | logs)" ;;
esac

if [[ "$ACTION" == "-h" || "$ACTION" == "--help" ]]; then
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

if [[ "$ACTION" == "logs" ]]; then
  exec docker logs -f --tail 100 "$STBL_CONTAINER"
fi

if [[ "$ACTION" == "status" ]]; then
  read -r avail_gib parked_gib _ < <(mem_counting)
  info "host UMA available: ${avail_gib} GiB (incl. ${parked_gib} GiB parked pagesets)"
  if ! docker inspect "$STBL_CONTAINER" >/dev/null 2>&1; then
    info "container $STBL_CONTAINER: not created"
    exit 0
  fi
  state="$(docker inspect -f '{{.State.Status}} (health={{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}})' "$STBL_CONTAINER")"
  img_id="$(docker inspect -f '{{.Config.Image}}' "$STBL_CONTAINER")"
  info "container $STBL_CONTAINER: $state  image=$img_id"
  host="$(probe_host)"
  if curl -fsS --max-time 3 "http://${host}:${STBL_PORT}/health" >/dev/null 2>&1; then
    info "endpoint http://${host}:${STBL_PORT}/health: OK"
    python3 - "http://${host}:${STBL_PORT}/v1/models" <<'PY' || true
import json, os, sys, urllib.request
req = urllib.request.Request(sys.argv[1])
key = os.environ.get("STBL_API_KEY")
if key:
    req.add_header("Authorization", f"Bearer {key}")
with urllib.request.urlopen(req, timeout=5) as resp:
    data = json.load(resp)
for m in data.get("data", []):
    print(f"[stblarge] model: id={m.get('id')} max_model_len={m.get('max_model_len')}")
PY
  else
    info "endpoint http://${host}:${STBL_PORT}/health: not ready"
  fi
  exit 0
fi

need_build() {
  [[ "$REBUILD" == "1" ]] && return 0
  local cur_hash
  cur_hash="$(docker image inspect -f '{{index .Config.Labels "stblarge.deps_hash"}}' "$STBL_IMAGE" 2>/dev/null || true)"
  [[ -z "$cur_hash" || "$cur_hash" != "$DEPS_HASH" ]]
}

print_plan() {
  local avail_gib parked_gib build_needed
  read -r avail_gib parked_gib _ < <(mem_counting)
  if [[ "$PREPARE" == "0" ]]; then
    build_needed="skipped (PREPARE=0)"
  elif need_build; then
    build_needed="yes (deps_hash=$DEPS_HASH)"
  else
    build_needed="no (image matches deps_hash=$DEPS_HASH)"
  fi
  cat <<EOF
[stblarge] plan ($ACTION):
  image           : $STBL_IMAGE (build: $build_needed)
  container       : $STBL_CONTAINER (user=${STBL_UID}:${STBL_GID}, stop_grace=${STOP_GRACE_PERIOD})
  model           : $STBL_MODEL
  cache_dir       : $STBL_CACHE_DIR -> /home/stbl/.cache/stblarge
  slot_save_path  : ${STBL_SLOT_SAVE_PATH:-<disabled>}
  listen          : ${STBL_BIND}:${STBL_PORT} (auth=$( [[ -n "$STBL_API_KEY" ]] && echo bearer-key || echo none ))
  ctx / cache     : --ctx $STBL_CTX --reported-max-output-tokens $STBL_MAX_OUTPUT_TOKENS --session-budget-gib $STBL_SESSION_BUDGET_GIB --max-prefixes $STBL_MAX_PREFIXES --prefix-min $STBL_PREFIX_MIN --prefill-chunk-s $STBL_PREFILL_CHUNK_S
  extra flags     : reserve=${STBL_RESERVE_GIB:-<auto>} cache_max=${STBL_CACHE_MAX_GIB:-<auto>} session_disk=${STBL_SESSION_DISK_GIB:-<auto>} parallel=$STBL_PARALLEL pf_fast=$STBL_PF_FAST pf_sm121=$STBL_PF_SM121 ds_ced=$STBL_DS_CED accept_heat=$STBL_ACCEPT_HEAT evict_phase=$STBL_EVICT_PHASE draft_res=$STBL_DRAFT_RESIDENT pf_protect=$STBL_PF_PROTECT msg_ckpt=$STBL_MESSAGE_CHECKPOINTS ctx_shift=$STBL_CONTEXT_SHIFT
  tier1 flags     : kv_fp4=$STBL_KV_FP4 l2_policy=$STBL_L2_POLICY draft_gcouple=$STBL_DRAFT_GCOUPLE eng_cache_mib=$STBL_ENGRAM_CACHE_MIB eng_draft_pf=$STBL_ENGRAM_DRAFT_PF eng_pad8=$STBL_ENGRAM_URING_PAD nvme_apst_ms=$STBL_NVME_APST_MS cpu_dma_lat=$STBL_CPU_DMA_LATENCY
  tier2 flags     : spec_sam=$STBL_SPEC_SAM spec_mem=$STBL_SPEC_MEM eng_prewarm=$STBL_ENGRAM_PREWARM eng_dedup=$STBL_ENGRAM_DEDUP eng_tinylfu=$STBL_ENGRAM_TINYLFU l20_prune=$STBL_L20_PRUNE(thr=$STBL_L20_PRUNE_THRESH) cpu_aff=$STBL_CPU_AFFINITY idx_prune=$STBL_IDX_PRUNE scale_comp=$STBL_SCALE_COMP ds_leaf=$STBL_DS_LEAF idx_mxf4=$STBL_IDX_MXF4 prefix_resume=$STBL_PREFIX_RESUME
  UMA available   : ${avail_gib} GiB (parked ${parked_gib} GiB; min required ${MEM_NEED_GIB} GiB, check=${MEM_CHECK})
EOF
}

# Validate configuration BEFORE locking or stopping any running container.
validate_common
if [[ "$ACTION" != "build" ]]; then
  validate_model_dir
fi

if [[ "$DRY_RUN" == "1" ]]; then
  print_plan
  compose_exec config -q && info "compose config syntax: OK"
  info "DRY_RUN=1: no changes made"
  exit 0
fi

# Single-instance lock
mkdir -p "$STATE_DIR" "$LOG_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another start.sh / stop.sh operation is already in progress ($STATE_DIR/start.lock)"

# Build-only action
if [[ "$ACTION" == "build" ]]; then
  if [[ "$REBUILD" == "1" ]] || need_build; then
    info "building $STBL_IMAGE (CUDA=$CUDA_VERSION ARCH=$ARCH MAX_JOBS=$MAX_JOBS deps_hash=$DEPS_HASH git=$GIT_SHA)..."
    compose_exec build stblarge
    info "build complete: $STBL_IMAGE"
  else
    info "image $STBL_IMAGE already up to date (deps_hash=$DEPS_HASH); pass REBUILD=1 to force"
  fi
  exit 0
fi

# Ensure host cache, slot, and session spill directories exist with user ownership before Docker mounts them.
mkdir -p "$STBL_CACHE_DIR" "$STBL_CACHE_DIR/slots" "$STBL_CACHE_DIR/sessions"
[[ -w "$STBL_CACHE_DIR" ]] || die "STBL_CACHE_DIR is not writable by $(id -un): $STBL_CACHE_DIR"

# Handle existing container
if docker inspect "$STBL_CONTAINER" >/dev/null 2>&1; then
  owner_label="$(docker inspect -f '{{index .Config.Labels "stblarge.recipe"}}' "$STBL_CONTAINER" 2>/dev/null || true)"
  [[ "$owner_label" == "$RECIPE_LABEL" ]] \
    || die "existing container '$STBL_CONTAINER' is not owned by $RECIPE_LABEL (label='$owner_label'); refusing to touch it"
  running="$(docker inspect -f '{{.State.Running}}' "$STBL_CONTAINER" 2>/dev/null || echo false)"
  if [[ "$ACTION" == "start" && "$running" == "true" ]]; then
    info "container $STBL_CONTAINER is already running (use './start.sh restart' to reload or './start.sh status' to inspect)"
    exit 0
  fi
  # Gracefully stop and archive logs before recreating
  STOP_LOCK_HELD=1 "$REPO_DIR/stop.sh"
fi

# Port availability check (after stopping our own container if restarting)
if command -v ss >/dev/null 2>&1; then
  if ss -ltnH "sport = :$STBL_PORT" 2>/dev/null | grep -q .; then
    die "host port $STBL_PORT is already in use; stop the listener or change STBL_PORT in .env"
  fi
fi

# UMA headroom check
if [[ "$MEM_CHECK" == "1" ]]; then
  read -r avail_gib parked_gib _ < <(mem_counting)
  if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' "$avail_gib" "$MEM_NEED_GIB"; then
    die "insufficient UMA headroom: ${avail_gib} GiB available (incl. ${parked_gib} GiB parked) < ${MEM_NEED_GIB} GiB required (override with MEM_CHECK=0)"
  fi
  info "UMA check OK: ${avail_gib} GiB available (incl. ${parked_gib} GiB parked)"
fi

# Build image if missing or drifted
if [[ "$PREPARE" != "0" ]]; then
  if need_build; then
    info "building $STBL_IMAGE (deps_hash=$DEPS_HASH)..."
    compose_exec build stblarge
  else
    info "image $STBL_IMAGE matches deps_hash=$DEPS_HASH (skipping build)"
  fi
else
  docker image inspect "$STBL_IMAGE" >/dev/null 2>&1 || die "PREPARE=0 set, but image $STBL_IMAGE does not exist locally"
fi

print_plan
info "starting $STBL_CONTAINER..."
compose_exec up -d --no-build --force-recreate stblarge

# Wait for /health == 200 {"status": "ok"} while watching container liveness
host="$(probe_host)"
health_url="http://${host}:${STBL_PORT}/health"
deadline=$(( SECONDS + START_WAIT_S ))
info "waiting up to ${START_WAIT_S}s for ${health_url} (model load may take 30-180s)..."

ready=0
while (( SECONDS < deadline )); do
  state="$(docker inspect -f '{{.State.Status}}' "$STBL_CONTAINER" 2>/dev/null || echo gone)"
  if [[ "$state" != "running" ]]; then
    warn "container exited prematurely (state=$state); last 50 log lines:"
    docker logs --tail 50 "$STBL_CONTAINER" >&2 || true
    die "container $STBL_CONTAINER failed during startup"
  fi
  if python3 - "$health_url" <<'PY' 2>/dev/null; then
import json, sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=3) as resp:
    if resp.status != 200:
        sys.exit(1)
    d = json.load(resp)
sys.exit(0 if d.get("status") == "ok" else 1)
PY
    ready=1
    break
  fi
  sleep 2
done

if (( ready == 0 )); then
  warn "timed out waiting for ${health_url}; last 40 log lines:"
  docker logs --tail 40 "$STBL_CONTAINER" >&2 || true
  die "server did not become ready within ${START_WAIT_S}s"
fi

info "server is ready at http://${host}:${STBL_PORT}"

# Post-ready semantic smoke check (explicit checks, no assert; API key read via env, never on CLI)
if [[ "$SMOKE_TEST" == "1" ]]; then
  info "running post-ready smoke test..."
  python3 - "http://${host}:${STBL_PORT}" <<'PY' || die "smoke test failed"
import json, os, sys, time, urllib.request

base = sys.argv[1]
headers = {"Content-Type": "application/json"}
key = os.environ.get("STBL_API_KEY")
if key:
    headers["Authorization"] = f"Bearer {key}"

req_m = urllib.request.Request(f"{base}/v1/models", headers=headers)
with urllib.request.urlopen(req_m, timeout=10) as r:
    models = json.load(r).get("data", [])
if not models:
    sys.exit("no models returned by /v1/models")
model_id = models[0]["id"]
max_len = models[0].get("max_model_len")

payload = json.dumps({
    "model": model_id,
    "messages": [{"role": "user", "content": "Reply with the single word OK."}],
    "max_tokens": 16,
    "temperature": 0.0,
}).encode("utf-8")

t0 = time.monotonic()
req_c = urllib.request.Request(f"{base}/v1/chat/completions", data=payload, headers=headers, method="POST")
with urllib.request.urlopen(req_c, timeout=180) as r:
    reply = json.load(r)
dt = time.monotonic() - t0

if reply.get("error") is not None:
    sys.exit(f"error in reply: {reply['error']}")
choices = reply.get("choices") or []
if not choices:
    sys.exit("missing choices in reply")
msg = choices[0].get("message") or {}
content = msg.get("content") or msg.get("reasoning_content") or ""
if not isinstance(content, str) or not content.strip():
    sys.exit("empty assistant reply")
text = content.strip()
if len(text) >= 12 and len(set(text)) <= 2:
    sys.exit(f"degenerate repeated output: {text!r}")

usage = reply.get("usage") or {}
print(f"[stblarge] smoke OK: model={model_id} max_model_len={max_len} "
      f"prompt_tok={usage.get('prompt_tokens')} comp_tok={usage.get('completion_tokens')} "
      f"elapsed={dt:.2f}s reply={text[:80]!r}")
PY
fi
