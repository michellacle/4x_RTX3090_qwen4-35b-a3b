#!/usr/bin/env bash
# daemon.sh — Qwen4-35B-A3B (W4A16) on 4x RTX 3090: clean entry point.
#
# usage: daemon.sh <start|stop|restart|status|watch>
#
#   start   start the profile's server(s) in the background; wait for
#           readiness (WAIT_S). Logs: $HERE/logs/<name>.log
#   stop    stop the profile's server(s) (stops the systemd unit first if
#           it manages this profile)
#   restart stop + start
#   status  one screen: unit, servers, API health, GPUs, host RAM
#   watch   FOREGROUND (systemd): block while the profile's server runs;
#           exit 1 as soon as it exits (systemd Restart=on-failure re-runs
#           us). Single-instance profiles only (general/agent/long1m).
#
# No container runtime is used: servers are host processes started with the
# image's own vllm (see serve-4x.sh).
#
# env (defaults; also read from /etc/qwen4-35b-a3b.env if present):
#   PROFILE [general]  general | agent | long1m | tp2x2
#   MODEL_DIR [~/ai/models/qwen4-35b-a3b-w4a16-fp8ple]
#   UPSTREAM_ROOT [~/ai/qwen4-35b-a3b-4x/upstream]
#   IMAGE_ROOT [~/ai/qwen4-35b-a3b-4x/image]
#   DRAFT_DIR [~/ai/models/qwen4-35b-a3b-dflash2]
#   general/agent/long1m: PORT [8020], GPUS [0,1,2,3]
#   tp2x2:               GPUS_A [0,1], PORT_A [8020], GPUS_B [2,3], PORT_B [8021]
#   MTP [2]  MAXLEN [262144]  MNBT [8192]  MAXSEQS [8]  UTIL [0.94]  KV [auto]
#   TEXT_ONLY [1]  SPEC [mtp]  WAIT_S [900]  FORCE [0]
#
# Profiles (README -> Profiles):
#   general  TP4 on all 4 GPUs, MTP-2, 262K context, TP4-safe sm_86 overlays
#   agent    general + RadixArk DFlash2 drafter (needs DRAFT_DIR + the
#            dflash2 overlay build)
#   long1m   general + FP8 KV cache, 1,048,576 context, 2 sequences
#   tp2x2    two TP2 replicas (GPU 0-1 / 2-3) with the full upstream overlay
#            set incl. the TP2 host all-reduce — fastest aggregate; needs
#            >= 96 GiB host RAM (each server pins ~45 GiB). Not managed by
#            the systemd unit — start it with: daemon.sh start
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/PINS"
ENV_FILE=${ENV_FILE:-/etc/qwen4-35b-a3b.env}
[ -f "$ENV_FILE" ] && set -a && . "$ENV_FILE" && set +a

PROFILE=${PROFILE:-general}
MODEL_DIR=${MODEL_DIR:-$HOME/ai/models/qwen4-35b-a3b-w4a16-fp8ple}
UPSTREAM_ROOT=${UPSTREAM_ROOT:-$HOME/ai/qwen4-35b-a3b-4x/upstream}
IMAGE_ROOT=${IMAGE_ROOT:-$HOME/ai/qwen4-35b-a3b-4x/image}
DRAFT_DIR=${DRAFT_DIR:-$HOME/ai/models/qwen4-35b-a3b-dflash2}
LOG_DIR=$HERE/logs
UNIT=qwen4-35b-a3b
mkdir -p "$LOG_DIR"

# ---------- profile -> server specs ----------
N_NAMES=()
case "$PROFILE" in
  general)
    N_NAMES=(qwen4-w4a16)
    GPUS=${GPUS:-0,1,2,3}; TP=4; PORT=${PORT:-8020}
    MTP=${MTP:-2}; MAXLEN=${MAXLEN:-262144}; MNBT=${MNBT:-8192}; MAXSEQS=${MAXSEQS:-8}; UTIL=${UTIL:-0.94}
    KV=${KV:-auto}; SPEC=${SPEC:-mtp}
    OVERLAYS=${OVERLAYS:-skinny86,draftw8,qsa86,w8dense,gdn86,hcfuse,moefast}
    SIBLINGS=0 ;;
  agent)
    N_NAMES=(qwen4-w4a16)
    GPUS=${GPUS:-0,1,2,3}; TP=4; PORT=${PORT:-8020}
    MTP=${MTP:-2}; MAXLEN=${MAXLEN:-262144}; MNBT=${MNBT:-8192}; MAXSEQS=${MAXSEQS:-8}; UTIL=${UTIL:-0.94}
    KV=${KV:-auto}; SPEC=dflash2
    OVERLAYS=${OVERLAYS:-skinny86,dflash2,draftw8,qsa86,w8dense,gdn86,hcfuse,moefast}
    SIBLINGS=0
    [ -d "$DRAFT_DIR" ] || { echo "agent profile needs the DFlash2 drafter at $DRAFT_DIR (install.sh drafter)"; exit 1; } ;;
  long1m)
    N_NAMES=(qwen4-w4a16)
    GPUS=${GPUS:-0,1,2,3}; TP=4; PORT=${PORT:-8020}
    MTP=${MTP:-2}; MAXLEN=${MAXLEN:-1048576}; MNBT=${MNBT:-4096}; MAXSEQS=${MAXSEQS:-2}; UTIL=${UTIL:-0.95}
    KV=fp8; SPEC=${SPEC:-mtp}
    OVERLAYS=${OVERLAYS:-skinny86,draftw8,qsa86,w8dense,gdn86,hcfuse,moefast}
    SIBLINGS=0 ;;
  tp2x2)
    N_NAMES=(qwen4-w4a16-a qwen4-w4a16-b)
    GPUS_A=${GPUS_A:-0,1}; PORT_A=${PORT_A:-8020}
    GPUS_B=${GPUS_B:-2,3}; PORT_B=${PORT_B:-8021}
    TP=2
    MTP=${MTP:-2}; MAXLEN=${MAXLEN:-262144}; MNBT=${MNBT:-8192}; MAXSEQS=${MAXSEQS:-8}; UTIL=${UTIL:-0.94}
    KV=${KV:-auto}; SPEC=${SPEC:-mtp}
    # full upstream set incl. the TP2 host all-reduce (hostar_ce/hostll/pov are TP2-only)
    OVERLAYS=${OVERLAYS:-skinny86,hostar_ce,hostll,draftw8,qsa86,w8dense,pov,gdn86,hcfuse,moefast}
    SIBLINGS=1 ;;
  *) echo "unknown PROFILE=$PROFILE (general|agent|long1m|tp2x2)"; exit 1 ;;
esac

spec_«redacted:secret-source»() { if [ "$PROFILE" = tp2x2 ]; then [ "$1" = 0 ] && echo "$GPUS_A" || echo "$GPUS_B"; else echo "$GPUS"; fi; }
spec_port() { if [ "$PROFILE" = tp2x2 ]; then [ "$1" = 0 ] && echo "$PORT_A" || echo "$PORT_B"; else echo "$PORT"; fi; }

precheck() {
  command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found (NVIDIA driver?)"; exit 1; }
  [ -d "$UPSTREAM_ROOT/patches" ] || { echo "upstream clone missing at $UPSTREAM_ROOT — run: install.sh upstream"; exit 1; }
  local sha
  sha=$(git -C "$UPSTREAM_ROOT" rev-parse HEAD 2>/dev/null || echo none)
  [ "$sha" = "$UPSTREAM_SHA" ] || { echo "upstream clone is at $sha but PINS requires $UPSTREAM_SHA — run: install.sh upstream"; exit 1; }
  [ -f "$MODEL_DIR/model.safetensors.index.json" ] || { echo "checkpoint missing at $MODEL_DIR — run: install.sh checkpoint"; exit 1; }
  [ -x "$IMAGE_ROOT/rootfs/usr/local/bin/vllm" ] || { echo "engine image env missing at $IMAGE_ROOT — run: install.sh image"; exit 1; }
}

running_pids() {  # names of profile servers whose pidfile process is alive
  local i n pid
  for i in "${!N_NAMES[@]}"; do
    n=${N_NAMES[$i]}
    pid=$(cat "$LOG_DIR/$n.pid" 2>/dev/null || true)
    [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null && echo "$n"
  done
}

start_one() {  # $1 = spec index; backgrounds and records the pid
  local i=$1 n
  n=${N_NAMES[$i]}
  if kill -0 "$(cat "$LOG_DIR/$n.pid" 2>/dev/null || echo 0)" 2>/dev/null; then
    echo "    $n already running"
    return 0
  fi
  echo "==> starting $n (GPUs $(spec_«redacted:secret-source» $i), TP$TP, port $(spec_port $i), profile $PROFILE)"
  NAME="$n" GPUS="$(spec_«redacted:secret-source» $i)" PORT="$(spec_port $i)" TP="$TP" \
  MTP="$MTP" MAXLEN="$MAXLEN" MNBT="$MNBT" MAXSEQS="$MAXSEQS" UTIL="$UTIL" KV="$KV" SPEC="$SPEC" \
  TEXT_ONLY="${TEXT_ONLY:-1}" OVERLAYS="$OVERLAYS" DRAFT_DIR="$DRAFT_DIR" FORCE="${FORCE:-0}" \
  SIBLINGS="$SIBLINGS" MODEL_DIR="$MODEL_DIR" UPSTREAM_ROOT="$UPSTREAM_ROOT" IMAGE_ROOT="$IMAGE_ROOT" \
  nohup bash "$HERE/serve-4x.sh" >> "$LOG_DIR/$n.log" 2>&1 &
  echo $! > "$LOG_DIR/$n.pid"
}

stop_one() {  # $1 = server name
  local n=$1 pid t=0
  pid=$(cat "$LOG_DIR/$n.pid" 2>/dev/null || true)
  if [ -z "${pid:-}" ] || ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$LOG_DIR/$n.pid"
    return 0
  fi
  kill -TERM "$pid" 2>/dev/null || true
  while kill -0 "$pid" 2>/dev/null && [ "$t" -lt 30 ]; do sleep 1; t=$((t + 1)); done
  if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
  rm -f "$LOG_DIR/$n.pid"
  echo "    stopped $n"
}

wait_ready() {  # $1 = port  $2 = name
  local port=$1 name=$2 t=0
  while [ "$t" -lt "${WAIT_S:-900}" ]; do
    if curl -fsS -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      echo "    $name ready on 127.0.0.1:$port"; return 0
    fi
    if ! kill -0 "$(cat "$LOG_DIR/$name.pid" 2>/dev/null || echo 0)" 2>/dev/null; then
      echo "    $name exited during startup — inspect with: tail -n 100 $LOG_DIR/$name.log"; return 1
    fi
    sleep 5; t=$((t + 5))
  done
  echo "    $name not ready after ${WAIT_S:-900}s (first boot compiles kernels; follow: tail -f $LOG_DIR/$name.log)"
  return 1
}

cmd_start() {
  precheck
  local rc=0 i
  for i in "${!N_NAMES[@]}"; do
    start_one "$i" || rc=1
  done
  [ "$rc" -eq 0 ] || exit 1
  for i in "${!N_NAMES[@]}"; do
    wait_ready "$(spec_port $i)" "${N_NAMES[$i]}" || rc=1
  done
  [ "$rc" -eq 0 ] || exit 1
  echo "profile $PROFILE up:$(for i in "${!N_NAMES[@]}"; do echo -n " 127.0.0.1:$(spec_port $i)"; done)"
}

cmd_stop() {
  local base
  base=$(basename "$UNIT" .service)
  if [ -f "/etc/systemd/system/$UNIT" ] && systemctl is-active --quiet "$base" 2>/dev/null; then
    echo "==> stopping systemd unit $base"
    systemctl stop "$base" || true
  fi
  local i
  for i in "${!N_NAMES[@]}"; do
    stop_one "${N_NAMES[$i]}"
  done
}

cmd_status() {
  local base
  base=$(basename "$UNIT" .service)
  echo "unit:   $(systemctl is-active "$base" 2>/dev/null || echo not-installed)  ($UNIT)"
  local i n pid h
  for i in "${!N_NAMES[@]}"; do
    n=${N_NAMES[$i]}
    pid=$(cat "$LOG_DIR/$n.pid" 2>/dev/null || echo none)
    [ "$pid" != none ] && ! kill -0 "$pid" 2>/dev/null && pid=dead
    h=no; curl -fsS -m 2 "http://127.0.0.1:$(spec_port $i)/health" >/dev/null 2>&1 && h=yes
    echo "server: $n  pid=$pid  health=$h  port=$(spec_port $i)  «redacted:secret-source»=$(spec_«redacted:secret-source» $i)"
  done
  echo "«redacted:secret-source»:   $(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ')"
  echo "ram:    $(awk '/^MemAvailable:/ {printf "%.0f GiB available", $2/1048576}' /proc/meminfo)"
}

cmd_watch() {
  [ "$PROFILE" = tp2x2 ] && { echo "systemd watch manages one server; tp2x2 is not unit-managed — use: daemon.sh start"; exit 1; }
  precheck
  local n=${N_NAMES[0]}
  if kill -0 "$(cat "$LOG_DIR/$n.pid" 2>/dev/null || echo 0)" 2>/dev/null; then
    stop_one "$n"   # stale instance from a previous run — replace it
  fi
  echo "watch: running $n in the foreground (pid becomes the unit's)"
  NAME="$n" GPUS="$(spec_«redacted:secret-source» 0)" PORT="$(spec_port 0)" TP="$TP" \
  MTP="$MTP" MAXLEN="$MAXLEN" MNBT="$MNBT" MAXSEQS="$MAXSEQS" UTIL="$UTIL" KV="$KV" SPEC="$SPEC" \
  TEXT_ONLY="${TEXT_ONLY:-1}" OVERLAYS="$OVERLAYS" DRAFT_DIR="$DRAFT_DIR" FORCE="${FORCE:-0}" \
  SIBLINGS="$SIBLINGS" MODEL_DIR="$MODEL_DIR" UPSTREAM_ROOT="$UPSTREAM_ROOT" IMAGE_ROOT="$IMAGE_ROOT" \
  exec bash "$HERE/serve-4x.sh"
}

case "${1:-}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart)
    if [ -f "/etc/systemd/system/$UNIT" ] && systemctl is-active --quiet "$(basename "$UNIT" .service)" 2>/dev/null; then
      systemctl restart "$(basename "$UNIT" .service)"
    else
      cmd_stop
      cmd_start
    fi ;;
  status) cmd_status ;;
  watch) cmd_watch ;;
  *) echo "usage: daemon.sh <start|stop|restart|status|watch>"; exit 2 ;;
esac
