#!/usr/bin/env bash
# Shared configuration, safe .env loading, GB10 UMA accounting, and validation
# for STBLarge Docker deployment on DGX Spark.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$REPO_DIR/docker-compose.spark.yml"
RECIPE_LABEL="stblarge-spark"
STATE_DIR="$REPO_DIR/.state"
LOG_DIR="$REPO_DIR/logs"

die()  { printf '[stblarge] ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf '[stblarge] WARN:  %s\n' "$*" >&2; }
info() { printf '[stblarge] %s\n' "$*"; }

# Load ./.env as literal KEY=value without executing shell code.
# Precedence: inline exported env > ./.env > defaults below.
load_env() {
  local env_file="$REPO_DIR/.env"
  if [[ -f "$env_file" ]]; then
    local _line _key _value
    while IFS= read -r _line || [[ -n "$_line" ]]; do
      [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
      _key="${BASH_REMATCH[2]}"
      _value="${BASH_REMATCH[3]}"
      if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
        _value="${BASH_REMATCH[1]}"
      else
        _value="${_value%%#*}"
        _value="${_value%"${_value##*[![:space:]]}"}"
      fi
      [[ -n "${!_key+set}" ]] || export "$_key=$_value"
    done < "$env_file"
  fi

  # Defaults (exported so docker compose sees exact same values)
  export STBL_MODEL="${STBL_MODEL:-$HOME/models/DeepSeek-V4.1-Flash-1214}"
  export STBL_CACHE_DIR="${STBL_CACHE_DIR:-$HOME/.cache/stblarge}"
  export STBL_SLOT_SAVE_PATH="${STBL_SLOT_SAVE_PATH:-/home/stbl/.cache/stblarge/slots}"

  export STBL_IMAGE="${STBL_IMAGE:-stblarge:spark}"
  export STBL_CONTAINER="${STBL_CONTAINER:-stblarge}"
  export STBL_HOSTNAME="${STBL_HOSTNAME:-stblarge}"
  export STBL_UID="${STBL_UID:-$(id -u)}"
  export STBL_GID="${STBL_GID:-$(id -g)}"
  export CUDA_VERSION="${CUDA_VERSION:-13.5.1}"
  export ARCH="${ARCH:-sm_121}"
  export MAX_JOBS="${MAX_JOBS:-8}"
  export STBL_RESTART="${STBL_RESTART:-no}"

  export STBL_BIND="${STBL_BIND:-127.0.0.1}"
  export STBL_PORT="${STBL_PORT:-8008}"
  export STBL_API_KEY="${STBL_API_KEY:-}"
  export STBL_SERVED_MODEL_NAME="${STBL_SERVED_MODEL_NAME:-}"

  export STBL_CTX="${STBL_CTX:-262144}"
  export STBL_MAX_OUTPUT_TOKENS="${STBL_MAX_OUTPUT_TOKENS:-32768}"
  export STBL_SESSION_BUDGET_GIB="${STBL_SESSION_BUDGET_GIB:-8}"
  export STBL_SESSION_DISK_GIB="${STBL_SESSION_DISK_GIB:-}"
  export STBL_MAX_PREFIXES="${STBL_MAX_PREFIXES:-8}"
  export STBL_PREFIX_MIN="${STBL_PREFIX_MIN:-64}"
  export STBL_PREFILL_CHUNK_S="${STBL_PREFILL_CHUNK_S:-0}"
  export STBL_PF_FAST="${STBL_PF_FAST:-0}"
  export STBL_PF_SM121="${STBL_PF_SM121:-0}"
  export STBL_DS_CED="${STBL_DS_CED:-0}"
  export STBL_ACCEPT_HEAT="${STBL_ACCEPT_HEAT:-0}"
  export STBL_EVICT_PHASE="${STBL_EVICT_PHASE:-0}"
  export STBL_DRAFT_RESIDENT="${STBL_DRAFT_RESIDENT:-0}"
  export STBL_PF_PROTECT="${STBL_PF_PROTECT:-0}"
  export STBL_KV_FP4="${STBL_KV_FP4:-1}"
  export STBL_L2_POLICY="${STBL_L2_POLICY:-1}"
  export STBL_DRAFT_GCOUPLE="${STBL_DRAFT_GCOUPLE:-0}"
  export STBL_ENGRAM_CACHE_MIB="${STBL_ENGRAM_CACHE_MIB:-0}"
  export STBL_ENGRAM_DRAFT_PF="${STBL_ENGRAM_DRAFT_PF:-0}"
  export STBL_ENGRAM_URING_PAD="${STBL_ENGRAM_URING_PAD:-0}"
  export STBL_NVME_APST_MS="${STBL_NVME_APST_MS:-0}"
  export STBL_CPU_DMA_LATENCY="${STBL_CPU_DMA_LATENCY:-0}"
  export STBL_SPEC_SAM="${STBL_SPEC_SAM:-1}"
  export STBL_SPEC_MEM="${STBL_SPEC_MEM:-1}"
  export STBL_ENGRAM_PREWARM="${STBL_ENGRAM_PREWARM:-1}"
  export STBL_ENGRAM_DEDUP="${STBL_ENGRAM_DEDUP:-1}"
  export STBL_ENGRAM_TINYLFU="${STBL_ENGRAM_TINYLFU:-1}"
  export STBL_L20_PRUNE="${STBL_L20_PRUNE:-0}"
  export STBL_L20_PRUNE_THRESH="${STBL_L20_PRUNE_THRESH:-0.35}"
  export STBL_L20_PRUNE_PATH="${STBL_L20_PRUNE_PATH:-}"
  export STBL_L20_DUMP="${STBL_L20_DUMP:-}"
  export STBL_CPU_AFFINITY="${STBL_CPU_AFFINITY:-1}"
  export STBL_IDX_PRUNE="${STBL_IDX_PRUNE:-0}"
  export STBL_SCALE_COMP="${STBL_SCALE_COMP:-1}"
  export STBL_SCALE_COMP_PATH="${STBL_SCALE_COMP_PATH:-/home/stbl/.cache/stblarge/mxfp4-scales.bin}"
  export STBL_DS_LEAF="${STBL_DS_LEAF:-1}"
  export STBL_IDX_MXF4="${STBL_IDX_MXF4:-1}"
  export STBL_PREFIX_RESUME="${STBL_PREFIX_RESUME:-1}"
  export STBL_MESSAGE_CHECKPOINTS="${STBL_MESSAGE_CHECKPOINTS:-0}"
  export STBL_CONTEXT_SHIFT="${STBL_CONTEXT_SHIFT:-0}"
  export STBL_RESERVE_GIB="${STBL_RESERVE_GIB:-2}"
  export STBL_CACHE_MAX_GIB="${STBL_CACHE_MAX_GIB:-}"
  export STBL_PARALLEL="${STBL_PARALLEL:-1}"
  export STBL_VISION="${STBL_VISION:-auto}"
  export STBL_VISION_ALLOW_REMOTE_URL="${STBL_VISION_ALLOW_REMOTE_URL:-0}"
  export STBL_EXTRA_ARGS="${STBL_EXTRA_ARGS:-}"

  export STOP_GRACE_PERIOD="${STOP_GRACE_PERIOD:-60s}"
  export STOP_TIMEOUT="${STOP_TIMEOUT:-60}"
  export START_WAIT_S="${START_WAIT_S:-600}"
  export MEM_CHECK="${MEM_CHECK:-1}"
  export MEM_NEED_GIB="${MEM_NEED_GIB:-32}"
  export SMOKE_TEST="${SMOKE_TEST:-1}"
  export LOG_MAX_MB="${LOG_MAX_MB:-100}"

  export GIT_SHA="${GIT_SHA:-$(git -C "$REPO_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}"
  export DEPS_HASH="${DEPS_HASH:-$(compute_deps_hash)}"
}

# 12-char build input fingerprint for image drift detection.
compute_deps_hash() {
  python3 - "$REPO_DIR" "$CUDA_VERSION" "$ARCH" <<'PY'
import hashlib, os, sys

repo, cuda_ver, arch = sys.argv[1], sys.argv[2], sys.argv[3]
h = hashlib.sha256()
h.update(f"cuda={cuda_ver}\narch={arch}\n".encode())

def add_file(rel):
    p = os.path.join(repo, rel)
    if os.path.isfile(p):
        h.update(rel.encode() + b"\0")
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        h.update(b"\0")

for rel in ("Dockerfile", ".dockerignore", "requirements.txt", "pyproject.toml"):
    add_file(rel)

stbl_dir = os.path.join(repo, "stbl")
for root, dirs, files in os.walk(stbl_dir):
    dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "build", "testdata"))
    for name in sorted(files):
        if name.endswith((".so", ".o", ".pyc")) or name in ("entconv", "entxconv", "f12conv", "f12resconv"):
            continue
        add_file(os.path.relpath(os.path.join(root, name), repo))

print(h.hexdigest()[:12])
PY
}

# GB10 true available UMA: /proc/meminfo MemAvailable + per-CPU parked pagesets.
# Prints: "<available GiB> <parked GiB> <parked bytes>"
mem_counting() {
  local mi="${1:-/proc/meminfo}" zi="${2:-/proc/zoneinfo}" pg="${3:-}"
  [[ -n "$pg" ]] || pg="$(getconf PAGESIZE 2>/dev/null || true)"
  case "$pg" in ''|*[!0-9]*) pg=4096 ;; esac
  [[ -r "$zi" ]] || zi=/dev/null
  awk -v page="$pg" -v rest_default=536870912 -v zfile="$zi" '
    FILENAME != zfile {
      if ($1 == "MemTotal:") total = $2 * 1024
      else if ($1 == "MemAvailable:") { avail = $2 * 1024; seen = 1 }
      next
    }
    {
      row = $0; gsub(/\r/, " ", row)
      t = row; sub(/^[ \t]+/, "", t); sub(/[ \t]+$/, "", t)
      if (t == "pagesets") { listed = 1; next }
      if (listed && substr($0, 1, 4) != "    " && substr($0, 1, 10) != "  vm stats") { listed = 0; next }
      if (!listed) next
      n = split(t, w, /[ \t]+/)
      if (w[1] != "count:" && w[1] != "high_min:") next
      if (n < 2 || w[2] !~ /^[0-9]+$/) { bad = 1; next }
      if (w[1] == "count:") count += w[2]; else rest += w[2]
    }
    END {
      if (!seen) exit 1
      parked = 0
      if (!bad && count > 0) {
        resting = rest > 0 ? rest * page : rest_default
        parked = count * page - resting
        if (parked < 0) parked = 0
      }
      a = avail + parked
      if (total > 0 && a > total) a = total
      printf "%.1f %.1f %.0f\n", a / 1073741824, parked / 1073741824, parked
    }' "$mi" "$zi"
}

is_uint()  { [[ "$1" =~ ^[0-9]+$ ]]; }
is_float() { [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; }

probe_host() {
  case "$STBL_BIND" in
    0.0.0.0|""|::) printf '127.0.0.1' ;;
    *) printf '%s' "$STBL_BIND" ;;
  esac
}

validate_common() {
  command -v docker >/dev/null 2>&1 || die "docker not found in PATH"
  docker compose version >/dev/null 2>&1 || die "docker compose plugin not available"
  [[ -f "$COMPOSE_FILE" ]] || die "missing compose file: $COMPOSE_FILE"
  [[ -f "$REPO_DIR/docker/seccomp-io_uring.json" ]] || die "missing seccomp profile: $REPO_DIR/docker/seccomp-io_uring.json"

  is_uint "$STBL_UID"  || die "STBL_UID must be a non-negative integer (got: $STBL_UID)"
  is_uint "$STBL_GID"  || die "STBL_GID must be a non-negative integer (got: $STBL_GID)"
  is_uint "$STBL_PORT" && (( STBL_PORT >= 1 && STBL_PORT <= 65535 )) || die "STBL_PORT must be 1..65535 (got: $STBL_PORT)"
  is_uint "$STBL_CTX" && (( STBL_CTX >= 1024 )) || die "STBL_CTX must be >= 1024 (got: $STBL_CTX)"
  is_uint "$STBL_MAX_OUTPUT_TOKENS" && (( STBL_MAX_OUTPUT_TOKENS >= 1 )) || die "STBL_MAX_OUTPUT_TOKENS must be >= 1 (got: $STBL_MAX_OUTPUT_TOKENS)"
  is_float "$STBL_SESSION_BUDGET_GIB" || die "STBL_SESSION_BUDGET_GIB must be a number (got: $STBL_SESSION_BUDGET_GIB)"
  is_uint "$STBL_MAX_PREFIXES" || die "STBL_MAX_PREFIXES must be a non-negative integer (got: $STBL_MAX_PREFIXES)"
  is_uint "$STBL_PREFIX_MIN" || die "STBL_PREFIX_MIN must be a non-negative integer (got: $STBL_PREFIX_MIN)"
  is_float "$STBL_PREFILL_CHUNK_S" || die "STBL_PREFILL_CHUNK_S must be a number (got: $STBL_PREFILL_CHUNK_S)"
  [[ "$STBL_PF_FAST" =~ ^[0123]$ ]] || die "STBL_PF_FAST must be 0, 1, 2, or 3 (got: $STBL_PF_FAST)"
  [[ "$STBL_PF_SM121" =~ ^[01234]$ ]] || die "STBL_PF_SM121 must be 0, 1, 2, 3, or 4 (got: $STBL_PF_SM121)"
  is_uint "$STBL_DS_CED" || die "STBL_DS_CED must be a non-negative integer (got: $STBL_DS_CED)"
  [[ "$STBL_ACCEPT_HEAT" =~ ^[01]$ ]] || die "STBL_ACCEPT_HEAT must be 0 or 1 (got: $STBL_ACCEPT_HEAT)"
  [[ "$STBL_EVICT_PHASE" =~ ^[01]$ ]] || die "STBL_EVICT_PHASE must be 0 or 1 (got: $STBL_EVICT_PHASE)"
  [[ "$STBL_DRAFT_RESIDENT" =~ ^[01]$ ]] || die "STBL_DRAFT_RESIDENT must be 0 or 1 (got: $STBL_DRAFT_RESIDENT)"
  is_uint "$STBL_PF_PROTECT" || die "STBL_PF_PROTECT must be a non-negative integer (got: $STBL_PF_PROTECT)"
  [[ "$STBL_KV_FP4" =~ ^[01]$ ]] || die "STBL_KV_FP4 must be 0 or 1 (got: $STBL_KV_FP4)"
  [[ "$STBL_L2_POLICY" =~ ^[01]$ ]] || die "STBL_L2_POLICY must be 0 or 1 (got: $STBL_L2_POLICY)"
  is_float "$STBL_DRAFT_GCOUPLE" || die "STBL_DRAFT_GCOUPLE must be a number (got: $STBL_DRAFT_GCOUPLE)"
  is_uint "$STBL_ENGRAM_CACHE_MIB" || die "STBL_ENGRAM_CACHE_MIB must be a non-negative integer (got: $STBL_ENGRAM_CACHE_MIB)"
  [[ "$STBL_ENGRAM_DRAFT_PF" =~ ^[01]$ ]] || die "STBL_ENGRAM_DRAFT_PF must be 0 or 1 (got: $STBL_ENGRAM_DRAFT_PF)"
  [[ "$STBL_ENGRAM_URING_PAD" =~ ^[01]$ ]] || die "STBL_ENGRAM_URING_PAD must be 0 or 1 (got: $STBL_ENGRAM_URING_PAD)"
  is_uint "$STBL_NVME_APST_MS" || die "STBL_NVME_APST_MS must be a non-negative integer (got: $STBL_NVME_APST_MS)"
  [[ "$STBL_CPU_DMA_LATENCY" =~ ^[01]$ ]] || die "STBL_CPU_DMA_LATENCY must be 0 or 1 (got: $STBL_CPU_DMA_LATENCY)"
  [[ "$STBL_SPEC_SAM" =~ ^[01]$ ]] || die "STBL_SPEC_SAM must be 0 or 1 (got: $STBL_SPEC_SAM)"
  [[ "$STBL_SPEC_MEM" =~ ^[01]$ ]] || die "STBL_SPEC_MEM must be 0 or 1 (got: $STBL_SPEC_MEM)"
  [[ "$STBL_ENGRAM_PREWARM" =~ ^[01]$ ]] || die "STBL_ENGRAM_PREWARM must be 0 or 1 (got: $STBL_ENGRAM_PREWARM)"
  [[ "$STBL_ENGRAM_DEDUP" =~ ^[01]$ ]] || die "STBL_ENGRAM_DEDUP must be 0 or 1 (got: $STBL_ENGRAM_DEDUP)"
  [[ "$STBL_ENGRAM_TINYLFU" =~ ^[01]$ ]] || die "STBL_ENGRAM_TINYLFU must be 0 or 1 (got: $STBL_ENGRAM_TINYLFU)"
  [[ "$STBL_L20_PRUNE" =~ ^[01]$ ]] || die "STBL_L20_PRUNE must be 0 or 1 (got: $STBL_L20_PRUNE)"
  is_float "$STBL_L20_PRUNE_THRESH" || die "STBL_L20_PRUNE_THRESH must be a number (got: $STBL_L20_PRUNE_THRESH)"
  is_uint "$STBL_PARALLEL" && (( STBL_PARALLEL >= 1 && STBL_PARALLEL <= 64 )) || die "STBL_PARALLEL must be 1..64 (got: $STBL_PARALLEL)"
  is_uint "$STOP_TIMEOUT" && (( STOP_TIMEOUT >= 5 )) || die "STOP_TIMEOUT must be >= 5 (got: $STOP_TIMEOUT)"
  is_uint "$START_WAIT_S" && (( START_WAIT_S >= 10 )) || die "START_WAIT_S must be >= 10 (got: $START_WAIT_S)"
  is_uint "$LOG_MAX_MB" && (( LOG_MAX_MB >= 1 )) || die "LOG_MAX_MB must be >= 1 (got: $LOG_MAX_MB)"
  is_float "$MEM_NEED_GIB" || die "MEM_NEED_GIB must be a number (got: $MEM_NEED_GIB)"

  if [[ -n "$STBL_RESERVE_GIB" ]]; then
    is_float "$STBL_RESERVE_GIB" || die "STBL_RESERVE_GIB must be a number (got: $STBL_RESERVE_GIB)"
  fi
  if [[ -n "$STBL_CACHE_MAX_GIB" ]]; then
    is_float "$STBL_CACHE_MAX_GIB" || die "STBL_CACHE_MAX_GIB must be a number (got: $STBL_CACHE_MAX_GIB)"
  fi
  if [[ -n "$STBL_SESSION_DISK_GIB" ]]; then
    is_float "$STBL_SESSION_DISK_GIB" || die "STBL_SESSION_DISK_GIB must be a number (got: $STBL_SESSION_DISK_GIB)"
  fi

  [[ "$STBL_CACHE_DIR" == /* ]] || die "STBL_CACHE_DIR must be an absolute path (no ~): $STBL_CACHE_DIR"

  if [[ "$STBL_BIND" != "127.0.0.1" && "$STBL_BIND" != "::1" && -z "$STBL_API_KEY" ]]; then
    warn "STBL_BIND=$STBL_BIND exposes the API beyond loopback without STBL_API_KEY set"
  fi
}

validate_model_dir() {
  [[ -n "$STBL_MODEL" && "$STBL_MODEL" == /* ]] \
    || die "STBL_MODEL must be an absolute host path (Compose does not expand ~): $STBL_MODEL"
  [[ -d "$STBL_MODEL" ]] || die "STBL_MODEL directory does not exist: $STBL_MODEL"
  [[ -f "$STBL_MODEL/config.json" ]] || die "STBL_MODEL is missing config.json: $STBL_MODEL"

  local incomplete
  incomplete="$(find "$STBL_MODEL" -maxdepth 2 \( -name '*.incomplete' -o -name '*.part' \) -print -quit 2>/dev/null || true)"
  if [[ -n "$incomplete" ]]; then
    die "model download is still incomplete (found $(basename "$incomplete")); wait for download to finish before starting"
  fi
}

compose_exec() {
  docker compose -f "$COMPOSE_FILE" "$@"
}
