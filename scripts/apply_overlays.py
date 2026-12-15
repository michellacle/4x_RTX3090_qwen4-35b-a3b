#!/usr/bin/env python3
"""Apply the upstream file overlays to this repo's vLLM venv.

Docker-free equivalent of the pinned image's read-only bind mounts
(patches/<overlay>/mounts.txt):

  * every selected overlay, in order: each mapped file is placed over the
    venv's vllm package (or into a local stand-in for a standalone
    container dir like /skinny86), after verifying the sha256 of the file
    being replaced against the overlay's stock.sha256. A mismatch aborts:
    the installed vLLM build differs from the one the overlays were
    verified against.
  * each overlay's env file is merged (later overlay wins); values that
    are container paths under a standalone dir are rewritten to the local
    stand-in path.
  * the original stock files are backed up under <stage>/venv-overlay/orig;
    --reset restores them before re-applying.

usage: apply_overlays.py --venv DIR --upstream DIR --stage DIR
                         --overlays a,b,c [--dry-run] [--reset]
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys

# standalone container dir -> env var the patched vLLM code reads for its location
STANDALONE_DIR_ENV = {
    "skinny86": "QWEN4_SKINNY86_DIR",
    "hcfuse": "QWEN4_HCFUSE_DIR",
    "moefast": "QWEN4_MOEFAST_DIR",
    "draftw8": "QWEN4_DRAFT_HEAD_W8_DIR",
    "hostar": "VLLM_HOST_ALLREDUCE_DIR",
    "tapdump": "QWEN4_TAP_DUMP_MODULE_DIR",
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vllm_pkg_dir(python):
    r = subprocess.run(
        [python, "-c",
         "import importlib.util as u, os; s = u.find_spec('vllm');"
         " print(os.path.dirname(list(s.submodule_search_locations)[0]) + '/vllm')"],
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("vllm not importable by %s:\n%s" % (python, r.stderr))
    pkg = r.stdout.strip()
    if not os.path.isdir(pkg):
        sys.exit("vllm package dir not found: %s" % pkg)
    return pkg


def parse_mounts(path):
    out = []
    if not os.path.isfile(path):
        return out
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        src, _, dst = line.partition(" ")
        out.append((src, dst.strip()))
    return out


def stock_rel(path):
    m = re.search(r"(?:^|/)(?:vllm-image|vllm)/(.+)$", path)
    return m.group(1) if m else path


def parse_stock(path):
    out = {}
    if not os.path.isfile(path):
        return out
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sha, _, p = line.partition("  ")
        out[stock_rel(p.strip())] = sha.strip()
    return out


def rel_of(dst):
    for marker in ("/dist-packages/vllm/", "/site-packages/vllm/"):
        if marker in dst:
            return dst.split(marker, 1)[1]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv", help="venv dir (its bin/python is used)")
    ap.add_argument("--python", help="explicit python interpreter (overrides --venv)")
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--overlays", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    if not args.python:
        if not args.venv:
            ap.error("one of --venv or --python is required")
        args.python = os.path.join(args.venv, "bin", "python")

    overlays = [o for o in re.split(r"[,\s]+", args.overlays) if o]
    pkg = vllm_pkg_dir(args.python)
    root = os.path.join(args.stage, "venv-overlay")
    applied, env, dirs = [], {}, []
    print("python: %s" % args.python)
    print("vllm package: %s" % pkg)

    if args.reset and os.path.isdir(root):
        orig = os.path.join(root, "orig")
        n = 0
        if os.path.isdir(orig):
            for dp, _, fns in os.walk(orig):
                for fn in fns:
                    rel = os.path.relpath(os.path.join(dp, fn), orig)
                    shutil.copy2(os.path.join(dp, fn), os.path.join(pkg, rel))
                    n += 1
        shutil.rmtree(root)
        print("reset: restored %d stock files" % n)

    for o in overlays:
        odir = os.path.join(args.upstream, "patches", o)
        if not os.path.isdir(odir):
            sys.exit("no overlay patches/%s" % o)
        print("overlay %s:" % o)
        stocks = parse_stock(os.path.join(odir, "stock.sha256"))
        for src, dst in parse_mounts(os.path.join(odir, "mounts.txt")):
            rel = rel_of(dst)
            if rel is not None:
                target = os.path.join(pkg, rel)
                want = stocks.get(rel) or stocks.get(os.path.basename(rel))
                if want:
                    got = sha256_of(target) if os.path.isfile(target) else "missing"
                    if got != want:
                        sys.exit("overlay %s: %s sha256 %s != verified stock %s; the installed "
                                 "vLLM build differs from the one the overlays were tested "
                                 "against - pin the matching vLLM build" % (o, rel, got, want))
                    print("  ok   %s (stock sha256)" % rel)
                elif os.path.isfile(target):
                    print("  note %s: no stock.sha256 pin; overwriting as-is" % rel)
                if not args.dry_run:
                    bak = os.path.join(root, "orig", rel)
                    if os.path.isfile(target) and not os.path.isfile(bak):
                        os.makedirs(os.path.dirname(bak), exist_ok=True)
                        shutil.copy2(target, bak)
                    s = os.path.join(odir, src)
                    if not os.path.isfile(s):
                        sys.exit("overlay %s: missing source file patches/%s/%s" % (o, o, src))
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    shutil.copy2(s, target)
                applied.append("%s\t%s\t%s" % (o, src, target))
            else:
                dname = dst.lstrip("/").split("/")[0]
                if dname not in STANDALONE_DIR_ENV:
                    sys.exit("overlay %s: unknown standalone dir /%s; add it to "
                             "STANDALONE_DIR_ENV" % (o, dname))
                if dname not in dirs:
                    dirs.append(dname)
                s = os.path.join(odir, src)
                local = os.path.join(root, dname, *dst.lstrip("/").split("/")[1:])
                if not args.dry_run:
                    os.makedirs(os.path.dirname(local), exist_ok=True)
                    shutil.copy2(s, local)
                applied.append("%s\t%s\t%s" % (o, src, local))
        envfile = os.path.join(odir, "env")
        if os.path.isfile(envfile):
            for line in open(envfile):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                k, _, v = line.partition("=")
                for d in dirs:
                    v = v.replace("/%s/" % d, "%s/%s/" % (root, d))
                    if v == "/%s" % d:
                        v = "%s/%s" % (root, d)
                env[k.strip()] = v.strip()

    if not args.dry_run:
        os.makedirs(args.stage, exist_ok=True)
        with open(os.path.join(args.stage, "applied.txt"), "w") as f:
            f.write("\n".join(applied) + "\n")
        for d in dirs:
            env[STANDALONE_DIR_ENV[d]] = "%s/%s" % (root, d)
        if "tapdump" in dirs:
            env["QWEN4_TAP_DUMP_DIR"] = "%s/tapdump" % args.stage
        with open(os.path.join(args.stage, "env"), "w") as f:
            f.write("\n".join("%s=%s" % (k, v) for k, v in env.items()) + "\n")
    print("%d files %sapplied; standalone dirs: %s"
          % (len(applied), "would be " if args.dry_run else "", ", ".join(dirs) or "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
