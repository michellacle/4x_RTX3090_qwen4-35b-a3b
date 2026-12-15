# Attribution

This repo is a deployment layer for consumer hardware. It contains no model
weights and no engine code of its own — everything it runs is pinned,
external, and credited here.

## Upstream engine recipe (Apache-2.0)

[lulakien/qwen4-35b-a3b-2x3090](https://github.com/lulakien/qwen4-35b-a3b-2x3090)
by M. Eren Yazicilar (@lulakien) — "Qwen4-35B-A3B on 2x RTX 3090: a vLLM recipe
for consumer Ampere GPUs". Pinned in `PINS` (`UPSTREAM_SHA`); cloned to
`~/ai/qwen4-35b-a3b-4x/upstream` at install time.

Used from it (at the pinned commit):

- `patches/` — the sm_86 kernel overlays (skinny86, hostar_ce, hostll, pov,
  draftw8, qsa86, w8dense, gdn86, hcfuse, moefast, dflash2, determinism),
  bind-mounted read-only over the pinned vLLM image.
- `quant/quantize_w4a16.py` + `sizes_bf16.json` / `sizes_fp8.json` — the
  W4A16 checkpoint builder (MIT-licensed, see below).
- `bench/` — the measurement harness behind the profile numbers (referenced
  in the README, not re-implemented here).

`serve-4x.sh` in this repo is a **modified copy** of the upstream
`launch/serve.sh`. The three intentional diffs are listed in its header and
in the README ("Diffs from upstream").

## Quantizer (MIT)

`quantize_w4a16.py` is copied from [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090)
(MIT), and the upstream repo carries its `quant/LICENSE`.

## Weights and drafter (Apache-2.0)

- `Qwen/Qwen4-35B-A3B` (BF16, expert shards 11–33 and config/tokenizer) and
  `Qwen/Qwen4-35B-A3B-FP8` (FP8 n-gram/PLE table shards 1–11) by the Qwen
  team, Hugging Face. Revisions pinned in `PINS`.
- `RadixArk/Qwen4-35B-A3B-Dflash2` — optional DFlash2 speculative drafter
  (agent profile). Revision pinned in `PINS`.

## Engine image

`vllm/vllm-openai` pinned by digest in `PINS` (a vLLM dev build, tag `qwen4`):
vLLM 0.1.dev26393+gf247de72b, torch 2.14.0+cu132, triton 3.8.0, python 3.14.
vLLM is Apache-2.0.

## This repo

Everything here (install/daemon/serve scripts, bench, systemd unit, docs) is
Copyright 2026 Michel Laclé, Apache-2.0 — see `LICENSE`.
