#!/usr/bin/env python3
"""Build the DFlash2 overlay files without Docker (docker-free port of
upstream patches/dflash2/apply_dflash2_patch.sh).

Takes the two stock vLLM files from the extracted engine image
(install.sh image), applies upstream's qwen4_dflash2_taps.diff with
`patch -p1 --fuzz=0`, verifies every sha256 against the pins upstream
tested, and byte-compiles the results with the engine's own python.

usage: build_dflash2.py --upstream DIR --python /path/to/engine/python
                        [--stage DIR] [--out DIR]
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

STOCK_MODEL = "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb"
STOCK_CONFIG = "307e3633a8449cf0f401e976e3247a69504f9061be2eb7894b62b5af5e03848a"
PATCHED_MODEL = "fd15b646f527be29798ac3fcebd1f05607a39af1ae552f9222423d6d039b1e69"
PATCHED_CONFIG = "568db3b2feab89b9b27b3aa29dd0742afb01959082cf1f07c15034226c1b8032"
MODEL_REL = "vllm/models/qwen4_exp/nvidia/model.py"
CONFIG_REL = "vllm/model_executor/models/config.py"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vllm_parent(python):
    r = subprocess.run(
        [python, "-c",
         "import importlib.util as u, os; "
         "print(os.path.dirname(list(u.find_spec('vllm').submodule_search_locations)[0]))"],
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("engine python cannot locate vllm:\n" + r.stderr)
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--stage", default="", help="overlay stage dir (orig backups)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    odir = os.path.join(args.upstream, "patches", "dflash2")
    diff = os.path.join(odir, "qwen4_dflash2_taps.diff")
    if not os.path.isfile(diff):
        sys.exit("missing %s" % diff)
    out = args.out or os.path.join(odir, "build")
    parent = vllm_parent(args.python)
    print("vllm package: %s/vllm" % parent)

    # stock files: prefer rootfs (stock), fall back to the orig backups that
    # apply_overlays.py keeps when another overlay set replaced the file
    stock_dir = os.path.join(out, "stock")
    orig_dir = os.path.join(args.stage, "venv-overlay", "orig") if args.stage else ""
    for rel, want in ((MODEL_REL, STOCK_MODEL), (CONFIG_REL, STOCK_CONFIG)):
        dst = os.path.join(stock_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        src = os.path.join(parent, rel)
        got = sha256_of(src) if os.path.isfile(src) else "missing"
        if got != want and orig_dir:
            for cand in (os.path.join(orig_dir, rel),
                         os.path.join(orig_dir, rel[len("vllm/"):])):
                if os.path.isfile(cand):
                    print("  stock from orig backup: %s (rootfs copy was replaced by another overlay)" % rel)
                    src = cand
                    break
        shutil.copy2(src, dst)
        got = sha256_of(dst)
        if got != want:
            sys.exit("stock %s sha256 %s != tested %s — the engine build differs from the "
                     "one upstream tested (rebuild requires the pinned image)" % (rel, got, want))
        print("  ok   stock %s" % rel)

    patched = os.path.join(out, "patched")
    shutil.rmtree(patched, ignore_errors=True)
    shutil.copytree(stock_dir, patched)
    r = subprocess.run(["patch", "-d", patched, "-p1", "--fuzz=0", "--forward", "--batch",
                        "--dry-run"], stdin=open(diff), capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("the diff does not apply cleanly to this engine's files:\n" + r.stderr)
    r = subprocess.run(["patch", "-d", patched, "-p1", "--fuzz=0", "--forward", "--batch"],
                       stdin=open(diff), capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("patch failed:\n" + r.stderr)
    for dp, _, fns in os.walk(patched):
        for fn in fns:
            if fn.endswith(".orig"):
                os.remove(os.path.join(dp, fn))
    for rel, want in ((MODEL_REL, PATCHED_MODEL), (CONFIG_REL, PATCHED_CONFIG)):
        got = sha256_of(os.path.join(patched, rel))
        if got != want:
            sys.exit("patched %s sha256 %s != tested %s — aborting" % (rel, got, want))
        print("  ok   patched %s" % rel)

    code = ("import sys; [compile(open(f).read(), f, 'exec') for f in sys.argv[1:]]; "
            "print('  ok   compiles')")
    r = subprocess.run([args.python, "-c", code,
                        os.path.join(patched, MODEL_REL), os.path.join(patched, CONFIG_REL)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("byte-compile failed:\n" + r.stderr)
    print(r.stdout.strip())

    with open(os.path.join(out, "vllm_dir.txt"), "w") as f:
        f.write(parent + "/vllm\n")
    print("done: %s" % patched)
    return 0


if __name__ == "__main__":
    sys.exit(main())
