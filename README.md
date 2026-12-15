# Qwen4-35B-A3B on 4× RTX 3090

Single-purpose deployment of **Qwen/Qwen4-35B-A3B** (Apache-2.0, released
2026-12-04) on **four 24 GB RTX 3090s** (Ampere sm_86, PCIe only — no NVLink).
vLLM engine, W4A16 checkpoint, systemd service, quick benchmark.
**No Docker, no container runtime, no root required** — the engine is a
pinned vLLM image extracted from its registry layers and run as a host
process.

The "35B" is a MoE core: 35B parameters, **~3.3B active per token** (256
routed experts, top-8, 40 layers). The checkpoint additionally stores a
**20.5B-parameter n-gram lookup table (PLE/Engram)** at layer 2 and a 0.9B
multi-token-prediction (MTP) head — **56.8B stored parameters, 113.7 GB in
BF16**. Hybrid attention (30 Gated DeltaNet + 10 sparse-attention layers) keeps
the KV cache at ~20.5 KB/token, so a full 1M-token context costs ~20 GB.

## Why this exists

Qwen's official vLLM day-0 recipe targets Hopper/Blackwell datacenter GPUs and
an FP8 checkpoint. **Ampere 3090s have no FP8 tensor cores**, and BF16 is
113.7 GB against 96 GB of VRAM — the official path is a dead end on this
hardware. This repo deploys the community-proven approach for exactly this
rig:

- **W4A16 checkpoint** — routed experts quantized to INT4 (Marlin kernels,
  which run on sm_86) from Qwen's own BF16 weights; everything else stays at
  Qwen's precision. The 20.5B n-gram table is Qwen's FP8 table and lives in
  **pinned host RAM** — it is a pure lookup (no GEMM), so it costs zero GPU
  math. The recipe, sm_86 kernel overlays and benchmark numbers come from the
  Apache-2.0 upstream
  [`lulakien/qwen4-35b-a3b-2x3090`](https://github.com/lulakien/qwen4-35b-a3b-2x3090),
  measured on 2× RTX 3090, PCIe, no NVLink — the same interconnect class.
- **Pinned engine** (vLLM dev build `0.1.dev26393+gf247de72b`, the upstream
  `qwen4` image tag) verified running Qwen4 on sm_86. The image is
  digest-pinned in [`PINS`](PINS) and fetched without Docker:
  `install.sh image` speaks the registry HTTP API directly, verifies every
  layer by digest, and extracts the image's rootfs (`~10 GB download, ~25 GB
  extracted`). The engine's python and `vllm` are then executed directly as
  host processes.
- **Pinned upstream commit** — the sm_86 overlays are file-patches verified
  against the engine's stock files sha256-by-sha256; `install.sh` clones the
  upstream at the pinned SHA and `scripts/apply_overlays.py` re-verifies every
  stock file before replacing it (a mismatch aborts — it means the engine and
  the patches disagree).

This repo adds the **4-GPU deployment layer**: profiles (TP4 single instance,
or two TP2 replicas), the docker-free engine + overlay plumbing, systemd unit,
install/checkpoint/bench scripts. It contains **no weights and no engine
code** — see [ATTRIBUTION.md](ATTRIBUTION.md).

## Requirements

Measured against the reference box (a 4× RTX 3090 rig, Ubuntu 24.04):

| | |
|---|---|
| GPUs | 4× 24 GB Ampere (RTX 3090 reference; PCIe, NVLink optional) |
| Driver | ≥ 595 (the pinned engine ships CUDA 13.2) |
| RAM | ≥ 64 GiB for one server; **≥ 96 GiB for the `tp2x2` profile** (each server pins ~45 GiB: n-gram table + staging) |
| Disk | ~130 GB peak in `~/ai/models` while building the checkpoint (~64 GB BF16 source, deleted as quantized + 20 GB FP8 table + ~46 GB W4A16 output), plus ~35 GB in `~/ai/qwen4-35b-a3b-4x/image` for the extracted engine |
| Software | git, python3 (stdlib only), curl, `patch` (agent profile), NVIDIA driver. **No Docker.** |

**GPU training takes priority over inference.** Every launch path refuses to
start when the target GPUs show > 500 MiB in use (override: `FORCE=1`, only
when you know what you're doing).

## Quickstart

```bash
git clone https://github.com/michellacle/4x_RTX3090_qwen4-35b-a3b && cd 4x_RTX3090_qwen4-35b-a3b

./install.sh                # prereqs, upstream clone, engine fetch+extract
                            # (~10 GB), checkpoint build (~1-3 h on GPU0),
                            # drafter, systemd
systemctl start qwen4-35b-a3b
./serve.sh bench            # ~2-minute sanity benchmark
curl -s http://127.0.0.1:8020/v1/models
```

`install.sh` steps are idempotent and individually re-runnable:
`prereqs | upstream | image | fetch-model | checkpoint | drafter | systemd`
(default `all`; `checkpoint` fetches the model sources itself if missing).
The checkpoint build streams the BF16 expert shards and deletes them as it
goes; it needs **GPU0 idle**.

API: OpenAI-compatible on `http://127.0.0.1:8020/v1`, model name
`qwen4-35b-a3b-w4a16`, qwen4 tool + reasoning parsers enabled. Thinking is on
by default — set `chat_template_kwargs: {"reasoning_effort": "high"}` (or
`"xhigh" / "low" / "none"`).

## Profiles

Set `PROFILE` in `/etc/qwen4-35b-a3b.env` (template: [.env.example](.env.example)),
or pass it to `serve.sh` / `daemon.sh`.

| profile | layout | context | for |
|---|---|---|---|
| `general` (default) | **TP4**, all 4 GPUs, one server, MTP-2 | 262K | mixed chat / prose / tool use; max context & concurrency per server |
| `agent` | TP4 + RadixArk **DFlash2** drafter (k=7) | 262K | code-heavy agent streams (needs `install.sh drafter`) |
| `long1m` | TP4 + **FP8 KV cache**, 2 sequences | **1,048,576** | one full 1M-token context (KV pool ~2.9M tokens at TP4) |
| `tp2x2` | **two TP2 replicas** (GPU 0–1 / 2–3, ports 8020/8021), full upstream overlay set incl. TP2 host all-reduce | 262K | max aggregate throughput; needs ≥ 96 GiB RAM |

Overlay notes: the per-GPU kernel overlays (`skinny86, draftw8, qsa86,
w8dense, gdn86, hcfuse, moefast`) are enabled in every profile. The
host-all-reduce overlays (`hostar_ce, hostll, pov`) are **TP2-specific** and
only enabled in `tp2x2`. Tune per profile with `OVERLAYS=` (comma list) in the
env file; stock vLLM (no overlays) is the always-safe fallback:
`OVERLAYS= ./daemon.sh start`.

Upstream mounts the overlays read-only into a container. Without containers,
`scripts/apply_overlays.py` applies them into the extracted engine instead:
in-package files are copied over the stock ones (stock sha256-verified first,
originals backed up), standalone dirs (`/skinny86`, `/hostar`, …) become
staging dirs under `$IMAGE_ROOT/overlay-stage`, and each overlay's `env` file
is merged with container paths rewritten to the local staging paths. `--reset`
restores the stock files, so switching profiles just re-applies.

### Performance

**Upstream-measured** (2× RTX 3090, PCIe x8/x8, no NVLink, 280 W cap,
gpu-unlock loaded; full overlay set + MTP-2): single stream **303** (prose) /
**382** (code) tok/s; 4 streams aggregate 763 / 913; 8 streams ~1,000–1,150;
cold 64K prefill ~6.2 s; warm agent turn at 16K 0.07 s; NLL within noise of
Qwen's FP8 reference. Stock engine (no overlays): 180 / 203 tok/s.

**On this rig** (fill in after `./serve.sh bench`):
- `tp2x2`: expected ≈ 2× the upstream single-replica numbers (two replicas of
  the measured config).
- `general/agent/long1m` (TP4): expected in the stock-baseline class per
  stream (~180–200 tok/s with the TP4-safe overlays), with ~2× prefill rate
  and ~2× the KV pool versus one replica.

The numbers in this table should come from **your** box:

| profile | 1× prose | 1× code | 4× mix (agg) | 64K TTFT |
|---|---|---|---|---|
| `general` | — | — | — | — |
| `tp2x2` | — | — | — | — |

## Operating

```bash
systemctl start|stop|restart|status qwen4-35b-a3b    # boot-persistent serving
./serve.sh status                                     # unit + servers + health + GPUs + RAM
./serve.sh logs                                       # tail -f the server log
./serve.sh bench                                      # quick benchmark, profile's port(s)
tail -f logs/qwen4-w4a16.log                          # engine log
```

The systemd unit runs `daemon.sh watch` — a foreground supervisor that
restarts the server if it exits; `Restart=on-failure` + `RestartSec=15`.
The server is an ordinary host process (pid under `logs/<name>.pid`), so
`systemctl` and `./serve.sh` both work without any container runtime. Config
is the plain env file `/etc/qwen4-35b-a3b.env` — `PROFILE`, `PORT`, `GPUS`,
`MAXLEN`, `MTP`, `KV`, `UTIL`, `TEXT_ONLY`, `SPEC`, … No env-file edit is
needed to switch profiles other than `PROFILE=`.

**Power limits**: decode is memory-bound (unaffected), prefill is
compute-bound. The reference box power-capped its cards (225–280 W); after a
reboot NVIDIA resets power limits — re-apply `sudo nvidia-smi -pl 225` per
card if you do this.

**gpu-unlock (optional)**: GeForce cards run BF16 tensor math at half rate
out of the box; [Zagitta's gpu-unlock](https://github.com/Zagitta/gpu-unlock)
module lifts that (71 → ~92 TFLOPS per the reference box), which mainly
speeds prefill. It is third-party kernel software that reprograms the GPU —
your call; this repo works with or without it.

## Layout on disk

| path | what |
|---|---|
| this repo | scripts + docs only (one model, one hardware config per repo) |
| `~/ai/qwen4-35b-a3b-4x/upstream` | upstream recipe clone at the pinned SHA (patches/, quant/, bench/) |
| `~/ai/qwen4-35b-a3b-4x/image/rootfs` | the pinned engine image, extracted (digest-verified layers) |
| `~/ai/qwen4-35b-a3b-4x/image/python` | path of the engine's python interpreter |
| `~/ai/qwen4-35b-a3b-4x/image/overlay-stage` | applied overlays: staged dirs, merged env, stock backups |
| `~/ai/models/qwen4-35b-a3b-w4a16-fp8ple` | the W4A16 checkpoint (~46 GB) |
| `~/ai/models/qwen4-35b-a3b-fp8` | Qwen's FP8 n-gram table shards (~20 GB, hard-linked into the checkpoint) |
| `~/ai/models/qwen4-35b-a3b-dflash2` | optional DFlash2 drafter (agent profile) |
| `~/.cache/qwen4-w4a16` | Triton kernel cache (first-boot compile artifacts) |
| `/etc/qwen4-35b-a3b.env` | operator config |
| `/etc/systemd/system/qwen4-35b-a3b.service` | the service |

Everything outside the repo is re-created by `install.sh` — the repo can be
deleted and re-cloned at any time.

## How the engine runs without Docker

- `install.sh image` → `scripts/fetch_image.py` pulls the digest-pinned image
  manifest + layers over the registry HTTP API (each layer sha256-verified
  against the manifest), extracts them in order into
  `~/ai/qwen4-35b-a3b-4x/image/rootfs`, and records the engine interpreter in
  `~/ai/qwen4-35b-a3b-4x/image/python`.
- `serve-4x.sh` runs the engine's own `vllm` console script with that
  interpreter (the console script's shebang points at an absolute
  `/usr/bin/python3` that would resolve to the host's python — so it is
  always invoked as `python3.14 /…/rootfs/usr/local/bin/vllm serve …`).
- `scripts/apply_overlays.py` replaces upstream's read-only bind mounts:
  in-package overlay files go over the stock ones (sha256-verified, backed
  up), standalone dirs go to the overlay stage, env files are merged with
  paths rewritten.
- The W4A16 quantizer (`upstream/quant/quantize_w4a16.py`) runs with the
  engine's python on GPU0 — same environment as upstream's container.
- `scripts/build_dflash2.py` is the docker-free port of upstream's
  `apply_dflash2_patch.sh` (stock files → `patch -p1` → sha256 pins →
  byte-compile with the engine's python).

## Diffs from upstream

`serve-4x.sh` is the upstream `launch/serve.sh` re-expressed for host
processes — same flags, same guards, same overlay semantics, minus the
container:

1. **No container**: the engine image is extracted once (`install.sh image`)
   and run directly; upstream's `docker run` + bind mounts become
   `apply_overlays.py` + the overlay stage (section above).
2. `UPSTREAM_ROOT` / `IMAGE_ROOT` — paths resolve against the local clones;
   the engine digest stays in `PINS`.
3. `SIBLINGS=1` — upstream aborts if *any* other container from the same
   image runs (its box has 59 GB RAM). Here the `tp2x2` profile starts a
   second server, gated on `SIBLING_MIN_GIB` (default 96) GiB of *available*
   RAM; the sibling check is a `pgrep` on the model path instead of
   `docker ps`.
4. Restart policy: `--restart unless-stopped` becomes the systemd unit
   (`Restart=on-failure`) — `daemon.sh start`-only servers do not
   self-restart.

## Pins and updates

Everything external is pinned in [`PINS`](PINS): upstream commit, engine image
digest, checkpoint revisions, drafter revision. To track upstream:

1. read upstream's recent commits (overlay changes usually mean a new engine
   build — check its `launch/image.env`);
2. update `UPSTREAM_SHA` / `IMAGE` in `PINS`;
3. `./install.sh upstream image` (the layer download is resumable; the
   overlay sha256 checks will refuse a mismatched combination);
4. restart and bench.

`daemon.sh` refuses to start when the cloned upstream commit disagrees with
`PINS` — don't mix them.

Qwen-side updates: if Qwen revises weights (they re-released the MTP head on
2026-12-07; the pinned `BF16_REV` already includes it), the upstream repo
documents a shard-level rebuild in `REPORT.md` section 1 — much cheaper than
a full checkpoint rebuild.

## Troubleshooting

| symptom | fix |
|---|---|
| `checkpoint missing` / `no model in …` | `./install.sh checkpoint` (needs GPU0 idle) |
| `engine not found` / `engine env missing` | `./install.sh image` |
| `GPU0 busy (… MiB)` | something else (service or training) is on the GPU — free it; `FORCE=1` overrides |
| `only N GiB host RAM available` | each server pins ~45 GiB; stop the other workload or use a single-instance profile |
| `SIBLINGS=1 needs >= 96 GiB` (tp2x2) | need ≥ 96 GiB available RAM for the second replica |
| `overlay … sha256 … != verified stock` | engine and patches disagree — `./install.sh upstream image` to restore the pinned pair |
| `upstream clone is at …` | `./install.sh upstream` |
| `another server already serves …` | stop it (`./daemon.sh stop`) or use the `tp2x2` profile |
| server dies in the first ~5 min | first boot compiles Triton kernels — wait (`WAIT_S`), watch `tail -f logs/<name>.log` |
| server not ready after 900 s | `tail -f logs/<name>.log`; the first request after boot also JITs the QSA path on sm_86 |
| slow prefill on stock cards | expected without gpu-unlock (GeForce BF16 half-rate); see above |

## License

This repo: Apache-2.0 ([LICENSE](LICENSE)). Model weights, engine image,
upstream recipe and drafter: see [ATTRIBUTION.md](ATTRIBUTION.md).
