#!/usr/bin/env bash
# serve-4x.sh — one vLLM server for the W4A16 build of Qwen4-35B-A3B,
#               running directly on the host (no container runtime needed).
#
# The docker-free equivalent of upstream launch/serve.sh: the pinned engine
# image is extracted to $IMAGE_ROOT/rootfs (install.sh image) and its own
# vllm binary is executed; the file overlays are applied into that python
# environment by scripts/apply_overlays.py (bind mounts become copied files,
# stock sha256-verified, with backup + --reset restore).
#
# usage: serve-4x.sh [extra vLLM flags]
# env (defaults in brackets):
#   NAME [qwen4-w4a16]  PORT [8020]  GPUS [0,1]  TP [2]
#   MTP [1]          draft tokens for the built-in MTP head; 0 = off
#   KV [auto]        auto = BF16 KV; fp8 = --kv-cache-dtype fp8
#   DET [0]          1 = append overlays detalign + determinism
#   LOCAL_ARGMAX [0] 1 = MTP drafts take a vocab-parallel argmax (needs draftw8)
#   DRAFT_HEAD []    fp8 = MTP draft uses an FP8 weight-only copy of lm_head
#   SPEC [mtp]       mtp = built-in MTP head; dflash2 = RadixArk DFlash2 drafter
#   ENGRAM [ram]     ram | disk
#   MAXLEN [262144]  UTIL [0.94]  MAXSEQS [8]  TEXT_ONLY [1]
#   MNBT []  CG_MAX []
#   OVERLAYS []      comma- or space-separated patch names under patches/
#   EXTRA_ENV []     extra "K=V" (space or comma separated)
#   VLLM_EXTRA []    extra vLLM flags, comma-separated
#   MODEL_DIR [~/ai/models/qwen4-35b-a3b-w4a16-fp8ple]
#   UPSTREAM_ROOT [~/ai/qwen4-35b-a3b-4x/upstream]
#   IMAGE_ROOT [~/ai/qwen4-35b-a3b-4x/image]
#   DRAFT_DIR [~/ai/models/qwen4-35b-a3b-dflash2]
#   SIBLINGS [0]     1 = allow another server from this model to run alongside
#   SIBLING_MIN_GIB [96]  MIN_HOST_GIB [45]
#   FORCE [0]        1 = skip the busy-GPU check
#   DRY_RUN [0]      1 = print the command only
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/PINS"
NAME=${NAME:-qwen4-w4a16}
PORT=${PORT:-8020}
GPUS=${GPUS:-0,1}
TP=${TP:-2}
MODEL_DIR=${MODEL_DIR:-$HOME/ai/models/qwen4-35b-a3b-w4a16-fp8ple}
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/qwen4-w4a16}
DRAFT_DIR=${DRAFT_DIR:-$HOME/ai/models/qwen4-35b-a3b-dflash2}
UPSTREAM_ROOT=${UPSTREAM_ROOT:-$HOME/ai/qwen4-35b-a3b-4x/upstream}
IMAGE_ROOT=${IMAGE_ROOT:-$HOME/ai/qwen4-35b-a3b-4x/image}
STAGE_DIR=${STAGE_DIR:-$IMAGE_ROOT/overlay-stage}
# the image is a Debian layout: engine python 3.14 + vllm live under
# /usr/bin/python3.14 and /usr/local/lib/python3.14/dist-packages; the vllm
# console script (shebang /usr/bin/python3) must be run with that interpreter
PY=$IMAGE_ROOT/rootfs/usr/bin/python3.14
[ -f "$IMAGE_ROOT/python" ] && PY=$(cat "$IMAGE_ROOT/python")
VLLM_BIN=$IMAGE_ROOT/rootfs/usr/local/bin/vllm
LOG_DIR=$HERE/logs
mkdir -p "$CACHE_DIR" "$LOG_DIR"
[ -x "$VLLM_BIN" ] || { echo "engine not found at $VLLM_BIN — run: install.sh image"; exit 1; }
[ -f "$MODEL_DIR/model.safetensors.index.json" ] || { echo "no model in $MODEL_DIR — run: install.sh checkpoint"; exit 1; }

ARGS=(--host "${HOST:-127.0.0.1}" --port "$PORT"
      --served-model-name qwen4-35b-a3b-w4a16 --trust-remote-code
      --tensor-parallel-size "$TP" --disable-custom-all-reduce
      --max-model-len "${MAXLEN:-262144}" --gpu-memory-utilization "${UTIL:-0.94}" --max-num-seqs "${MAXSEQS:-8}"
      --enable-prefix-caching --enable-prompt-tokens-details
      --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
[ "${TEXT_ONLY:-1}" = 1 ] && ARGS+=(--language-model-only) || ARGS+=(--limit-mm-per-prompt '{"image":4,"video":0}')
case "${KV:-auto}" in auto) ;; fp8) ARGS+=(--kv-cache-dtype fp8) ;; *) echo "KV=auto|fp8"; exit 1 ;; esac
case "${ENGRAM:-ram}" in
  ram)
    # The n-gram PLE table (~20 GiB) is allocated as PINNED host RAM; pinning
    # more than RLIMIT_MEMLOCK hangs the loader. Fall back to disk offload.
    _ml=$(ulimit -l 2>/dev/null || echo unlimited)
    if [ "$_ml" != "unlimited" ] && [ "${_ml:-0}" -lt 21000000 ] 2>/dev/null; then
      echo "note: RLIMIT_MEMLOCK (${_ml} KiB) < ~20 GiB n-gram table — ENGRAM=ram unavailable, using disk offload"
      ARGS+=(--engram-config.disk_offload true)
    fi ;;
  disk) ARGS+=(--engram-config.disk_offload true) ;;
  *) echo "ENGRAM=ram|disk"; exit 1 ;;
esac
MTP=${MTP:-1}
OVERLAYS="${OVERLAYS:-}"; OVERLAYS="${OVERLAYS//,/ }"
[ "${DET:-0}" = 1 ] && OVERLAYS="$OVERLAYS detalign determinism"
case "${SPEC:-mtp}" in
  mtp) DH=""; [ -n "${DRAFT_HEAD:-}" ] && DH=",\"draft_lm_head_quantization\":\"$DRAFT_HEAD\""
       [ "${LOCAL_ARGMAX:-0}" = 1 ] && DH="$DH,\"use_local_argmax_reduction\":true"
       [ "$MTP" != 0 ] && ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"index_share_for_mtp_iteration\":true$DH}") ;;
  dflash2)
    [[ " ${OVERLAYS:-} " == *" dflash2 "* ]] || { echo "SPEC=dflash2 needs OVERLAYS to include dflash2"; exit 1; }
    [ -d "$DRAFT_DIR" ] || { echo "SPEC=dflash2 needs the drafter at $DRAFT_DIR — run: install.sh drafter"; exit 1; }
    DKV=""; [ "${KV:-auto}" = fp8 ] && { DKV=',"kv_cache_dtype":"bfloat16"'; ARGS+=(--block-size 2304); }
    ARGS+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":7$DKV}")
    MTP=dflash2-k7 ;;
  *) echo "SPEC=mtp|dflash2"; exit 1 ;;
esac
[ -n "${CG_MAX:-}" ] && ARGS+=(--compilation-config "{\"max_cudagraph_capture_size\":$CG_MAX}")
[ -n "${MNBT:-}" ] && ARGS+=(--max-num-batched-tokens "$MNBT")

# ---- overlays: applied into the engine's python env (no bind mounts) ----
STAGE_ENV=()
if [ -n "${OVERLAYS:-}" ]; then
  [ -d "$UPSTREAM_ROOT/patches" ] || { echo "upstream clone missing at $UPSTREAM_ROOT — run: install.sh upstream"; exit 1; }
  for o in $OVERLAYS; do
    [ -d "$UPSTREAM_ROOT/patches/$o" ] || { echo "no overlay patches/$o"; exit 1; }
  done
  if [[ " $OVERLAYS " == *" dflash2 "* ]] && [ ! -f "$UPSTREAM_ROOT/patches/dflash2/build/patched/vllm/models/qwen4_exp/nvidia/model.py" ]; then
    echo "the dflash2 overlay needs its build first (patches/dflash2/build) — see the agent-profile notes in the README"; exit 1
  fi
  "$PY" "$HERE/scripts/apply_overlays.py" --python "$PY" --upstream "$UPSTREAM_ROOT" \
    --stage "$STAGE_DIR" --overlays "$(echo $OVERLAYS | tr ' ' ',')" --reset
  if [ -f "$STAGE_DIR/env" ]; then
    while IFS= read -r kv; do
      case "$kv" in ''|'#'*) ;; *) STAGE_ENV+=("$kv");; esac
    done < "$STAGE_DIR/env"
  fi
fi

ENVV=(NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 VLLM_USE_RUST_FRONTEND=1
      TRITON_CACHE_DIR="$CACHE_DIR/triton" CUDA_VISIBLE_DEVICES="$GPUS"
      CPATH="$IMAGE_ROOT/rootfs/usr/include${CPATH:+:$CPATH}")
VLLM_EXTRA=${VLLM_EXTRA:-}
EXTRA_ENV=${EXTRA_ENV:-}
ENVV+=(${STAGE_ENV[@]+"${STAGE_ENV[@]}"})
IFS=',' read -r -a _ee <<< "${EXTRA_ENV:-}"
for kv in ${_ee[@]+"${_ee[@]}"}; do [ -n "$kv" ] && ENVV+=("$kv"); done

VLLM_EXTRA=${VLLM_EXTRA:-}
EXTRA_ENV=${EXTRA_ENV:-}
CMD=("$PY" "$VLLM_BIN" serve "$MODEL_DIR" ${ARGS[@]+"${ARGS[@]}"} ${VLLM_EXTRA//,/ } "$@")
if [ "${DRY_RUN:-0}" = 1 ]; then
  printf 'ENV:'; printf ' %q' ${ENVV[@]+"${ENVV[@]}"}; printf '\nCMD:'; printf ' %q' "${CMD[@]}"; printf '\n'
  exit 0
fi

if [ "${FORCE:-0}" != 1 ]; then
  for g in ${GPUS//,/ }; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    [ "${used:-0}" -gt 500 ] && { echo "GPU$g busy (${used} MiB); free it or FORCE=1"; exit 1; }
  done
fi
# Not bypassed by FORCE: one server pins ~45 GB of host RAM (n-gram table + staging,
# ~50 GB peak while loading); a second server alongside exhausted host memory and
# crashed the machine (upstream incident 2026-12-04).
if [ "${SIBLINGS:-0}" != 1 ]; then
  others=$(pgrep -f -- "$MODEL_DIR" | grep -vx "^$$\$" || true)
  [ -z "$others" ] || { echo "another server already serves $MODEL_DIR (pid: $others)"$'\n'"stop it (daemon.sh stop) or set SIBLINGS=1"; exit 1; }
fi
avail_gib=$(( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) / 1048576 ))
if [ "${SIBLINGS:-0}" = 1 ]; then
  [ "$avail_gib" -ge "${SIBLING_MIN_GIB:-96}" ] || { echo "SIBLINGS=1 needs >= ${SIBLING_MIN_GIB:-96} GiB host RAM free (have $avail_gib)"; exit 1; }
else
  [ "$avail_gib" -ge "${MIN_HOST_GIB:-45}" ] || { echo "only ${avail_gib} GiB host RAM available; a server needs ~45 GiB (MIN_HOST_GIB=${MIN_HOST_GIB:-45})"; exit 1; }
fi

printf '%q ' env ${ENVV[@]+"${ENVV[@]}"} "${CMD[@]}" > "$LOG_DIR/$NAME.last_cmd.txt"; echo >> "$LOG_DIR/$NAME.last_cmd.txt"
echo "starting $NAME on 127.0.0.1:$PORT (GPUs $GPUS TP$TP MTP=$MTP KV=${KV:-auto} ENGRAM=${ENGRAM:-ram} OVERLAYS='${OVERLAYS:-}')"
exec env ${ENVV[@]+"${ENVV[@]}"} "${CMD[@]}"
