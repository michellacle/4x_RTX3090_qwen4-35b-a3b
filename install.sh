#!/usr/bin/env bash
# install.sh — Qwen4-35B-A3B (W4A16) on 4x RTX 3090.
#
# usage: install.sh [step ...]      (default: all)
#
# No container runtime or root is required: the pinned vLLM image is
# downloaded from Docker Hub as raw registry layers (digest-verified) and
# extracted into a self-contained Python environment (scripts/fetch_image.py).
#
# steps (each idempotent, safe to re-run; order given):
#   prereqs     verify NVIDIA driver, GPUs, disk, RAM, build tools
#   upstream    clone the pinned upstream recipe (patches/, quant/, bench/)
#               into $UPSTREAM_ROOT
#   image       fetch + extract the pinned vLLM image into $IMAGE_ROOT/py
#   fetch-model download the checkpoint sources: BF16 expert shards (~64 GB)
#               + FP8 PLE table (~20 GB) — no GPU needed
#   checkpoint  build the W4A16 checkpoint from the fetched sources on GPU0
#               (~1-3 h; GPU0 must be idle — training has priority)
#   drafter     fetch the optional RadixArk DFlash2 drafter (agent profile)
#   systemd     write /etc/qwen4-35b-a3b.env + the systemd unit (needs sudo;
#               without it, prints the manual steps)
#   all         prereqs upstream image checkpoint drafter systemd
#
# env: MODEL_DIR, UPSTREAM_ROOT, IMAGE_ROOT, DRAFT_DIR, FORCE, HF_TOKEN
#
# Disk budget: ~130 GB peak in $MODEL_ROOT while building the checkpoint
# (~64 GB BF16 source, deleted as quantized + 20 GB FP8 table + ~46 GB
# W4A16 output); ~30 GB more in $IMAGE_ROOT for the extracted engine env.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/PINS"

MODEL_DIR=${MODEL_DIR:-$HOME/ai/models/qwen4-35b-a3b-w4a16-fp8ple}
UPSTREAM_ROOT=${UPSTREAM_ROOT:-$HOME/ai/qwen4-35b-a3b-4x/upstream}
IMAGE_ROOT=${IMAGE_ROOT:-$HOME/ai/qwen4-35b-a3b-4x/image}
DRAFT_DIR=${DRAFT_DIR:-$HOME/ai/models/qwen4-35b-a3b-dflash2}
MODEL_ROOT=$(dirname "$MODEL_DIR")
ENV_FILE=/etc/qwen4-35b-a3b.env
UNIT=/etc/systemd/system/qwen4-35b-a3b.service
SUDO=sudo
[ "${NO_SUDO:-0}" = 1 ] && SUDO=""

step_prereqs() {
  echo "== prereqs"
  local fail=0
  command -v nvidia-smi >/dev/null || { echo "  MISSING: nvidia-smi (NVIDIA driver)"; fail=1; }
  command -v git >/dev/null || { echo "  MISSING: git"; fail=1; }
  command -v python3 >/dev/null || { echo "  MISSING: python3"; fail=1; }
  command -v patch >/dev/null || echo "  WARNING: 'patch' missing — the agent profile (dflash2) needs it"
  [ "$fail" = 0 ] || return 1
  local n major
  n=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
  echo "  gpus: $(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tr '\n' '; ')"
  [ "$n" -ge 4 ] || echo "  WARNING: $n GPUs visible; this repo is designed for 4"
  major=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  echo "  driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  [ "${major:-0}" -ge 595 ] || echo "  WARNING: driver major $major < 595; the pinned image ships CUDA 13.2 (needs >= 595)"
  local avail_kb free_gb
  if [ -d "$MODEL_ROOT" ]; then
    avail_kb=$(df -k "$MODEL_ROOT" | awk 'NR==2 {print $4}')
  else
    avail_kb=$(df -k "$HOME" | awk 'NR==2 {print $4}')
    echo "  note: $MODEL_ROOT does not exist yet (created at fetch time); showing $HOME"
  fi
  free_gb=$(( ${avail_kb:-0} / 1048576 ))
  echo "  disk: ${free_gb} GB free at $MODEL_ROOT (need ~130 GB for the checkpoint build)"
  [ "$free_gb" -ge 100 ] || echo "  WARNING: < 100 GB free; the checkpoint build needs ~130 GB peak"
  local gib
  gib=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 ))
  echo "  ram:  ${gib} GiB total (a server pins ~45 GiB; tp2x2 profile wants >= 96 GiB)"
  [ "$gib" -ge 64 ] || echo "  WARNING: < 64 GiB RAM — even one server may not fit its pinned n-gram table"
  [ "$gib" -ge 96 ] || echo "  note: tp2x2 profile needs >= 96 GiB RAM"
}

step_upstream() {
  echo "== upstream recipe ($UPSTREAM_ROOT)"
  if [ -d "$UPSTREAM_ROOT/.git" ]; then
    local cur
    cur=$(git -C "$UPSTREAM_ROOT" rev-parse HEAD 2>/dev/null || echo none)
    if [ "$cur" = "$UPSTREAM_SHA" ]; then
      echo "  already at $UPSTREAM_SHA"
      return 0
    fi
    echo "  clone is at $cur, pin is $UPSTREAM_SHA — re-cloning"
    rm -rf "$UPSTREAM_ROOT"
  fi
  mkdir -p "$(dirname "$UPSTREAM_ROOT")"
  git clone --quiet "$UPSTREAM_REPO" "$UPSTREAM_ROOT"
  git -C "$UPSTREAM_ROOT" checkout --quiet "$UPSTREAM_SHA"
  local head
  head=$(git -C "$UPSTREAM_ROOT" rev-parse HEAD)
  [ "$head" = "$UPSTREAM_SHA" ] || { echo "  pin check failed: $head"; return 1; }
  echo "  cloned at $UPSTREAM_SHA"
}

step_image() {
  echo "== engine image (raw registry fetch -> $IMAGE_ROOT/py)"
  if [ -x "$IMAGE_ROOT/rootfs/usr/bin/python3.14" ] && [ -d "$IMAGE_ROOT/rootfs/usr/local/lib/python3.14/dist-packages/vllm" ]; then
    echo "  already extracted: $IMAGE_ROOT/rootfs"
    return 0
  fi
  python3 "$HERE/scripts/fetch_image.py" --out "$IMAGE_ROOT" --digest "$IMAGE" --extract
}

resolve_token() {
  [ -n "${HF_TOKEN:-}" ] && return 0
  for t in "$HOME/ai/huggingface/token" "$HOME/.cache/huggingface/token"; do
    if [ -f "$t" ]; then HF_TOKEN=$(tr -d '[:space:]' < "$t"); return 0; fi
  done
  return 1
}

fetch_model() {
  local src="$MODEL_ROOT/qwen4-35b-a3b-bf16-src"
  local fp8="$MODEL_ROOT/qwen4-35b-a3b-fp8"
  export HF_HUB_DISABLE_XET=1
  echo "  -> small files (config, tokenizer) from $BF16_REPO@$BF16_REV"
  python3 "$HERE/scripts/hf_fetch.py" tree "$BF16_REPO" "$BF16_REV" "$src"
  echo "  -> BF16 expert shards 11-33 (~64 GB), 2 in flight"
  seq 11 33 | xargs -P2 -I{} sh -c \
    'f=$(printf "model-%05d-of-00033.safetensors" {}); python3 "$0" files "$1" "$2" "$3" "$f"' \
    "$HERE/scripts/hf_fetch.py" "$BF16_REPO" "$BF16_REV" "$src"
  echo "  -> FP8 PLE table shards 1-11 (~20 GB) from $FP8_REPO@$FP8_REV"
  python3 "$HERE/scripts/hf_fetch.py" files "$FP8_REPO" "$FP8_REV" "$fp8" \
    model.safetensors.index.json config.json \
    $(seq -f "model-%05g-of-00033.safetensors" 1 11 | tr '\n' ' ')
}

step_fetch_model() {
  echo "== checkpoint sources (download only, no GPU)"
  if [ -n "${HF_TOKEN:-}" ]; then echo "  HF token: found (using it)"; else
    if resolve_token; then echo "  HF token: found (using it)"; else
      echo "  HF token: none found (HF_TOKEN, ~/ai/huggingface/token, ~/.cache/huggingface/token)";
      echo "            public download continues unauthenticated (rate-limited)"; fi
  fi
  fetch_model
  echo "  sources ready under $MODEL_ROOT"
}

step_checkpoint() {
  echo "== checkpoint (W4A16 build from Qwen's weights)"
  if [ -f "$MODEL_DIR/model.safetensors.index.json" ]; then
    echo "  already built: $MODEL_DIR ($(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1))"
    return 0
  fi
  [ -x "$IMAGE_ROOT/rootfs/usr/bin/python3.14" ] || { echo "  engine env missing — run: install.sh image"; return 1; }
  local src="$MODEL_ROOT/qwen4-35b-a3b-bf16-src"
  local fp8="$MODEL_ROOT/qwen4-35b-a3b-fp8"
  [ -f "$src/model-00033-of-00033.safetensors" ] || fetch_model
  echo "  -> quantizing W4A16 on GPU0 (~1-3 h; streams and deletes the BF16 shards)"
  if [ "${FORCE:-0}" != 1 ]; then
    local used
    used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "${used:-0}" -gt 500 ]; then
      echo "  GPU0 busy (${used} MiB in use). Stop whatever is using it — GPU training has"
      echo "  priority — or re-run with FORCE=1."
      return 1
    fi
  fi
  "$IMAGE_ROOT/rootfs/usr/bin/python3.14" "$UPSTREAM_ROOT/quant/quantize_w4a16.py" \
    --bf16 "$src" --fp8 "$fp8" --out "$MODEL_DIR" \
    --sizes "$UPSTREAM_ROOT/quant/sizes_bf16.json" --sizes-fp8 "$UPSTREAM_ROOT/quant/sizes_fp8.json" \
    --device cuda:0 --wait --delete-src
  if [ ! -f "$MODEL_DIR/model.safetensors.index.json" ]; then
    echo "  quantize finished but $MODEL_DIR/model.safetensors.index.json is missing — inspect the run above"
    return 1
  fi
  echo "  checkpoint ready: $MODEL_DIR ($(du -sh "$MODEL_DIR" | cut -f1))"
}

step_drafter() {
  echo "== optional DFlash2 drafter (agent profile)"
  if [ -d "$DRAFT_DIR" ] && [ -n "$(ls -A "$DRAFT_DIR" 2>/dev/null)" ]; then
    echo "  drafter weights already at $DRAFT_DIR"
  else
    resolve_token || true
    python3 "$HERE/scripts/hf_fetch.py" tree "$DRAFTER_REPO" "$DRAFTER_REV" "$DRAFT_DIR"
    # tree mode skips *.safetensors (used for the big checkpoint shards);
    # the drafter's single weight file has to come via files mode
    python3 "$HERE/scripts/hf_fetch.py" files "$DRAFTER_REPO" "$DRAFTER_REV" "$DRAFT_DIR" model.safetensors
  fi
  local build="$UPSTREAM_ROOT/patches/dflash2/build/patched/vllm/models/qwen4_exp/nvidia/model.py"
  if [ -f "$build" ]; then
    echo "  dflash2 overlay build present"
    return 0
  fi
  [ -x "$IMAGE_ROOT/rootfs/usr/bin/python3.14" ] || { echo "  engine env missing — run: install.sh image"; return 1; }
  command -v patch >/dev/null || { echo "  'patch' is required for the dflash2 overlay build"; return 1; }
  echo "  building the dflash2 overlay (sha256-verified)"
  "$IMAGE_ROOT/rootfs/usr/bin/python3.14" "$HERE/scripts/build_dflash2.py" \
    --upstream "$UPSTREAM_ROOT" --python "$IMAGE_ROOT/rootfs/usr/bin/python3.14" \
    --stage "$IMAGE_ROOT/overlay-stage"
}

step_systemd() {
  echo "== systemd + env file"
  if ! command -v sudo >/dev/null || ! sudo -n true 2>/dev/null; then
    echo "  sudo not available non-interactively — to install the unit yourself:"
    echo "    sudo bash -c 'install -m 644 $HERE/.env.example /etc/qwen4-35b-a3b.env'"
    echo "    sudo bash -c "sed 's|@REPO_DIR@|$HERE|g' $HERE/systemd/qwen4-35b-a3b.service | tee $UNIT""
    echo "    sudo systemctl daemon-reload && sudo systemctl enable qwen4-35b-a3b.service"
    echo "  (or skip systemd entirely: $HERE/serve.sh start)"
    return 0
  fi
  if [ ! -f "$ENV_FILE" ]; then
    $SUDO install -m 644 "$HERE/.env.example" "$ENV_FILE"
    echo "  wrote $ENV_FILE (edit PROFILE etc. there)"
  else
    echo "  $ENV_FILE exists (left untouched)"
  fi
  sed "s|@REPO_DIR@|$HERE|g" "$HERE/systemd/qwen4-35b-a3b.service" | $SUDO tee "$UNIT" >/dev/null
  $SUDO systemctl daemon-reload
  $SUDO systemctl enable qwen4-35b-a3b.service
  echo "  unit enabled (NOT started)."
  echo "  start it when the GPUs are free:  systemctl start qwen4-35b-a3b"
  echo "  (or manually:  $HERE/serve.sh start)"
}

main() {
  local steps=()
  if [ $# -eq 0 ]; then
    steps=(prereqs upstream image checkpoint drafter systemd)
  else
    while [ $# -gt 0 ]; do
      case "$1" in
        all) steps+=(prereqs upstream image checkpoint drafter systemd) ;;
        prereqs | upstream | image | fetch-model | checkpoint | drafter | systemd) steps+=("$1") ;;
        -h | --help) sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "unknown step: $1 (see header)"; exit 2 ;;
      esac
      shift
    done
  fi
  local s
  for s in "${steps[@]}"; do
    case "$s" in
      fetch-model) step_fetch_model ;;
      *) "step_$s" ;;
    esac
  done
  echo
  echo "done. Next:  $HERE/serve.sh status   (then: serve.sh start / bench)"
}
main "$@"
