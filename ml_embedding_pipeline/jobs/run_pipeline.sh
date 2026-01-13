#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_NAME="$(basename "$0")"

export PIP_ROOT_USER_ACTION="${PIP_ROOT_USER_ACTION:-ignore}"
export PYTHONPATH="${PYTHONPATH:-}"
if [[ -z "$PYTHONPATH" ]]; then
  export PYTHONPATH="$ROOT_DIR"
else
  export PYTHONPATH="$ROOT_DIR:$PYTHONPATH"
fi

LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/ml_embedding_pipeline.log}"
PID_FILE="${PID_FILE:-$LOG_DIR/ml_embedding_pipeline.pid}"
ENV_FILE="${ENV_FILE:-$ROOT_DIR/ml_embedding_pipeline/jobs/.env}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MAMBA_PREFIX="${MAMBA_PREFIX:-/data/ml6_study/.py311}"
MAMBA_PYTHON="${MAMBA_PYTHON:-3.11}"
SETTINGS="${SETTINGS:-$ROOT_DIR/ml_embedding_pipeline/config/settings.yaml}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$ROOT_DIR/artifacts}"
REQUIREMENTS_FILE="${REQUIREMENTS_FILE:-$ROOT_DIR/requirements.txt}"

BACKFILL_START_DT="${BACKFILL_START_DT:-}"
BACKFILL_END_DT="${BACKFILL_END_DT:-}"
DEFAULT_BACKFILL_START_DT="2023-01-01T00:00:00Z"
DEFAULT_BACKFILL_END_DT="2026-01-01T00:00:00Z"
DEVICE="${DEVICE:-cpu}"

DAILY_ONCE="${DAILY_ONCE:-1}"
DAILY_INTERVAL_SEC="${DAILY_INTERVAL_SEC:-}"

usage() {
  cat <<EOF
Usage:
  $SCRIPT_NAME start   [--start-dt <ISO8601Z>] [--end-dt <ISO8601Z>] [--feature-version vYYYYMMDD_HHMM] [--no-tail]
  $SCRIPT_NAME stop
  $SCRIPT_NAME status

Env (DB):
  POSTGRES_DSN or POSTGRES_HOST/PORT/USER/PASSWORD/DB

Env (optional):
  MAMBA_PREFIX, MAMBA_PYTHON, REQUIREMENTS_FILE
  PYTHON_BIN, SETTINGS, ARTIFACT_ROOT, LOG_DIR, LOG_FILE, PID_FILE, DEVICE
  DAILY_ONCE=1 (default) or DAILY_INTERVAL_SEC=3600 (loop)

Examples:
  $SCRIPT_NAME start
  DAILY_INTERVAL_SEC=3600 $SCRIPT_NAME start
EOF
}

ts() { date -Is; }
log() { echo "[$(ts)] $*"; }

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || { log "missing command: $1"; exit 1; }
}

load_env_file() {
  if [[ -f "$ENV_FILE" ]]; then
    log "stage=envfile_load file=$ENV_FILE"
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
  fi
}

micromamba_bin() {
  local candidates=()
  if [[ -n "${MICROMAMBA_EXE:-}" ]]; then
    candidates+=("$MICROMAMBA_EXE")
  fi

  local p
  p="$(type -P micromamba 2>/dev/null || true)"
  if [[ -n "$p" ]]; then
    candidates+=("$p")
  fi

  candidates+=("$HOME/.local/bin/micromamba" "/root/.local/bin/micromamba" "/usr/local/bin/micromamba" "/usr/bin/micromamba")

  for p in "${candidates[@]}"; do
    if [[ -n "$p" && -x "$p" ]]; then
      echo "$p"
      return 0
    fi
  done
  return 1
}

requirements_fingerprint() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$REQUIREMENTS_FILE" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$REQUIREMENTS_FILE" | awk '{print $1}'
  else
    wc -c "$REQUIREMENTS_FILE" | awk '{print $1}'
  fi
}

db_dsn() {
  if [[ -n "${POSTGRES_DSN:-}" ]]; then
    echo "$POSTGRES_DSN"
    return 0
  fi
  local host="${POSTGRES_HOST:-}"
  local port="${POSTGRES_PORT:-5432}"
  local user="${POSTGRES_USER:-}"
  local password="${POSTGRES_PASSWORD:-}"
  local db="${POSTGRES_DB:-}"

  local missing=()
  [[ -z "$host" ]] && missing+=("POSTGRES_HOST")
  [[ -z "$user" ]] && missing+=("POSTGRES_USER")
  [[ -z "$password" ]] && missing+=("POSTGRES_PASSWORD")
  [[ -z "$db" ]] && missing+=("POSTGRES_DB")
  if [[ ${#missing[@]} -gt 0 ]]; then
    log "missing DB env vars: ${missing[*]} (set POSTGRES_DSN or export POSTGRES_HOST/PORT/USER/PASSWORD/DB; or put them in $ENV_FILE)"
    exit 1
  fi

  echo "postgresql://${user}:${password}@${host}:${port}/${db}"
}

py() {
  if [[ -x "$MAMBA_PREFIX/bin/python" ]]; then
    "$MAMBA_PREFIX/bin/python" "$@"
  elif micromamba_bin >/dev/null 2>&1; then
    "$(micromamba_bin)" run -p "$MAMBA_PREFIX" python "$@"
  else
    "$PYTHON_BIN" "$@"
  fi
}

pip_install() {
  if [[ -x "$MAMBA_PREFIX/bin/python" ]]; then
    "$MAMBA_PREFIX/bin/python" -m pip install "$@"
  elif micromamba_bin >/dev/null 2>&1; then
    "$(micromamba_bin)" run -p "$MAMBA_PREFIX" python -m pip install "$@"
  else
    "$PYTHON_BIN" -m pip install "$@"
  fi
}

ensure_python_env() {
  log "stage=env_precheck mamba_prefix=$MAMBA_PREFIX"
  if [[ ! -x "$MAMBA_PREFIX/bin/python" ]]; then
    local mm
    mm="$(micromamba_bin 2>/dev/null || true)"
    if [[ -z "$mm" ]]; then
      log "micromamba binary not found and $MAMBA_PREFIX/bin/python missing; falling back to PYTHON_BIN=$PYTHON_BIN"
    else
      log "stage=env_create using micromamba=$mm (python=$MAMBA_PYTHON)"
      "$mm" create -y -p "$MAMBA_PREFIX" -c conda-forge "python=$MAMBA_PYTHON" pip
      log "stage=env_create done"
    fi
  fi

  local ver
  ver="$(py -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || true)"
  if [[ -z "$ver" ]]; then
    log "failed to run python via micromamba/pydirect"
    exit 1
  fi
  if py - <<'PY'
import sys
sys.exit(0 if (sys.version_info[0] == 3 and sys.version_info[1] >= 10) else 2)
PY
  then
    :
  else
    log "python too old: $ver (need Python >= 3.10). Set MAMBA_PREFIX to a py>=3.10 env, or set PYTHON_BIN."
    exit 1
  fi
  log "stage=env_precheck python_version=$ver"
}

ensure_deps() {
  if [[ ! -f "$REQUIREMENTS_FILE" ]]; then
    log "requirements file not found: $REQUIREMENTS_FILE"
    exit 1
  fi
  local fp marker
  fp="$(requirements_fingerprint)"
  if [[ -x "$MAMBA_PREFIX/bin/python" ]] || micromamba_bin >/dev/null 2>&1; then
    marker="$MAMBA_PREFIX/.deps_${fp}.ok"
  else
    marker="$LOG_DIR/.deps_${fp}.ok"
  fi

  if [[ -f "$marker" ]]; then
    log "stage=deps_install already_ok requirements_sha=$fp"
    return 0
  fi

  log "stage=deps_install start requirements=$REQUIREMENTS_FILE sha=$fp"
  pip_install --upgrade pip
  pip_install -r "$REQUIREMENTS_FILE"
  rm -f "$MAMBA_PREFIX"/.deps_*.ok 2>/dev/null || true
  touch "$marker"
  log "stage=deps_install done"
}

ensure_db_objects() {
  local dsn
  dsn="$(db_dsn)"
  log "stage=db_precheck dsn=${dsn%%:*}://***"

  local rels=(
    "ml.feature_versions"
    "ml.feature_jobs"
    "ml.match_embeddings_raw"
    "ml.match_embeddings_selected"
    "ml.team_embeddings"
    "ml.match_team_strength"
    "ml.v_train_matches"
  )

  local missing=0
  for rel in "${rels[@]}"; do
    local ok
    ok="$(psql "$dsn" -v ON_ERROR_STOP=1 -Atc "SELECT to_regclass('$rel') IS NOT NULL;")"
    if [[ "$ok" != "t" ]]; then
      log "missing: $rel"
      missing=1
    fi
  done

  if [[ $missing -eq 1 ]]; then
    log "stage=db_bootstrap running ddl SQL"
    psql "$dsn" -v ON_ERROR_STOP=1 -f "$ROOT_DIR/ml_embedding_pipeline/sql/ddl_ml.sql"
    log "stage=db_bootstrap done"
  else
    log "stage=db_precheck all objects exist"
  fi

  # Always apply view definition (CREATE OR REPLACE) to keep it in sync with the DB schema.
  log "stage=db_view_apply applying v_train_matches"
  psql "$dsn" -v ON_ERROR_STOP=1 -f "$ROOT_DIR/ml_embedding_pipeline/sql/view_train_matches.sql"
  log "stage=db_view_apply done"
}

run_pipeline() {
  mkdir -p "$LOG_DIR"
  log "pipeline_root=$ROOT_DIR"
  log "settings=$SETTINGS artifact_root=$ARTIFACT_ROOT device=$DEVICE"

  require_cmd psql
  ensure_python_env
  ensure_deps
  ensure_db_objects

  local feature_version="${1:-}"

  log "stage=train start feature_version=${feature_version:-auto}"
  if [[ -n "$feature_version" ]]; then
    py -m ml_embedding_pipeline.train.train_multitask \
      --settings "$SETTINGS" \
      --artifact-root "$ARTIFACT_ROOT" \
      --feature-version "$feature_version" \
      --start-dt "$BACKFILL_START_DT" \
      --end-dt "$BACKFILL_END_DT" \
      --device "$DEVICE"
  else
    py -m ml_embedding_pipeline.train.train_multitask \
      --settings "$SETTINGS" \
      --artifact-root "$ARTIFACT_ROOT" \
      --start-dt "$BACKFILL_START_DT" \
      --end-dt "$BACKFILL_END_DT" \
      --device "$DEVICE"
  fi
  log "stage=train done"

  if [[ -z "$feature_version" ]]; then
    feature_version="$(ls -1dt "$ARTIFACT_ROOT"/v*/ 2>/dev/null | head -n 1 | xargs -n1 basename 2>/dev/null || true)"
    if [[ -z "$feature_version" ]]; then
      log "failed to infer latest feature version from $ARTIFACT_ROOT"
      exit 1
    fi
  fi

  log "stage=backfill_embed_write start feature_version=$feature_version"
  py -m ml_embedding_pipeline.jobs.run_backfill \
    --settings "$SETTINGS" \
    --artifact-root "$ARTIFACT_ROOT" \
    --feature-version "$feature_version" \
    --skip-train \
    --start-dt "$BACKFILL_START_DT" \
    --end-dt "$BACKFILL_END_DT" \
    --device "$DEVICE"
  log "stage=backfill_embed_write done"

  if [[ -n "$DAILY_INTERVAL_SEC" ]]; then
    log "stage=daily loop interval_sec=$DAILY_INTERVAL_SEC"
    while true; do
      py -m ml_embedding_pipeline.jobs.run_daily \
        --settings "$SETTINGS" \
        --artifact-root "$ARTIFACT_ROOT" \
        --device "$DEVICE"
      sleep "$DAILY_INTERVAL_SEC"
    done
  elif [[ "$DAILY_ONCE" == "1" ]]; then
    log "stage=daily once"
    py -m ml_embedding_pipeline.jobs.run_daily \
      --settings "$SETTINGS" \
      --artifact-root "$ARTIFACT_ROOT" \
      --device "$DEVICE"
    log "stage=daily done"
  else
    log "stage=daily skipped (DAILY_ONCE=0 and DAILY_INTERVAL_SEC unset)"
  fi
}

start_cmd() {
  local feature_version=""
  local tail_logs=1

  load_env_file

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --start-dt) BACKFILL_START_DT="$2"; shift 2 ;;
      --end-dt) BACKFILL_END_DT="$2"; shift 2 ;;
      --feature-version) feature_version="$2"; shift 2 ;;
      --env-prefix) MAMBA_PREFIX="$2"; shift 2 ;;
      --no-tail) tail_logs=0; shift ;;
      -h|--help) usage; exit 0 ;;
      *) log "unknown arg: $1"; usage; exit 1 ;;
    esac
  done

  BACKFILL_START_DT="${BACKFILL_START_DT:-$DEFAULT_BACKFILL_START_DT}"
  BACKFILL_END_DT="${BACKFILL_END_DT:-$DEFAULT_BACKFILL_END_DT}"

  mkdir -p "$LOG_DIR"
  if [[ -f "$PID_FILE" ]]; then
    local old_pid
    old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" >/dev/null 2>&1; then
      log "already running pid=$old_pid (pidfile=$PID_FILE)"
      exit 1
    fi
  fi

  : > "$LOG_FILE"
  log "starting in background; log_file=$LOG_FILE" | tee -a "$LOG_FILE"

  (
    set -euo pipefail
    cd "$ROOT_DIR"
    run_pipeline "$feature_version"
  ) >>"$LOG_FILE" 2>&1 &

  local pid=$!
  echo "$pid" > "$PID_FILE"
  log "started pid=$pid" | tee -a "$LOG_FILE"

  if [[ $tail_logs -eq 1 ]]; then
    log "tailing logs (Ctrl+C to stop tail; pipeline continues)" | tee -a "$LOG_FILE"
    tail -n 200 -f "$LOG_FILE"
  fi
}

stop_cmd() {
  if [[ ! -f "$PID_FILE" ]]; then
    log "not running (pidfile missing: $PID_FILE)"
    exit 0
  fi
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -z "$pid" ]]; then
    log "pidfile empty: $PID_FILE"
    exit 1
  fi
  if kill -0 "$pid" >/dev/null 2>&1; then
    log "stopping pid=$pid"
    local pgid
    pgid="$(ps -o pgid= "$pid" 2>/dev/null | tr -d ' ' || true)"
    if [[ -n "$pgid" ]]; then
      kill -TERM "-$pgid" >/dev/null 2>&1 || kill "$pid" >/dev/null 2>&1 || true
    else
      kill "$pid" >/dev/null 2>&1 || true
    fi
  else
    log "process not found pid=$pid"
  fi
  rm -f "$PID_FILE"
}

status_cmd() {
  if [[ ! -f "$PID_FILE" ]]; then
    log "status=stopped"
    exit 0
  fi
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1; then
    log "status=running pid=$pid log=$LOG_FILE"
  else
    log "status=stale_pidfile pid=$pid"
  fi
}

cmd="${1:-}"
shift || true

case "$cmd" in
  start) start_cmd "$@" ;;
  stop) stop_cmd ;;
  status) status_cmd ;;
  ""|-h|--help) usage ;;
  *) log "unknown command: $cmd"; usage; exit 1 ;;
esac
