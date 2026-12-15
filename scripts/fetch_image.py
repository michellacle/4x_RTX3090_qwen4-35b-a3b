#!/usr/bin/env python3
"""Fetch the pinned vLLM image from Docker Hub as raw layers and extract it.

This box has no container runtime (and no root), so instead of docker pull
we speak the registry HTTP API directly, verify every layer by digest, and
extract the image into a self-contained Python environment:

    <out>/rootfs/...                    extracted image rootfs
    <out>/py/                           the image's CPython as a venv-like env:
                                        bin/python*, lib/python3.14/ (stdlib +
                                        dist-packages) copied from the rootfs
    <out>/manifest.json                 layer digests + sizes (audit trail)
    <out>/layers/                       compressed layer blobs (deletable after
                                        a successful extract)

usage: fetch_image.py --out DIR --digest sha256:... [--arch amd64] [--extract]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

TOKEN_URL = ("https://auth.docker.io/token?service=registry.docker.io"
             "&scope=repository:%s:pull")
REG = "https://registry-1.docker.io/v2/%s/manifests/%s"
BLOB = "https://registry-1.docker.io/v2/%s/blobs/%s"


def get(url, token=None, accept=None):
    headers = {"User-Agent": "qwen4-35b-a3b-4x-install/1.0"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=120)


def sha256_stream(r, dst):
    h = hashlib.sha256()
    with open(dst, "wb") as f:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--digest", required=True)
    ap.add_argument("--repo", default="vllm/vllm-openai")
    ap.add_argument("--arch", default="amd64")
    ap.add_argument("--extract", action="store_true")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(os.path.join(out, "layers"), exist_ok=True)
    digest = args.digest.split("sha256:", 1)[-1]

    token = json.loads(
        get(TOKEN_URL % args.repo).read())["token"]
    accepts = ("application/vnd.oci.image.index.v1+json, "
               "application/vnd.docker.distribution.manifest.list.v2+json, "
               "application/vnd.oci.image.manifest.v1+json, "
               "application/vnd.docker.distribution.manifest.v2+json")
    m = get(REG % (args.repo, "sha256:" + digest), token, accepts)
    data = json.loads(m.read())
    if "manifests" in data:
        pick = [x for x in data["manifests"]
                if x.get("platform", {}).get("architecture") == args.arch
                and x.get("platform", {}).get("os") == "linux"]
        if not pick:
            sys.exit("no %s manifest in the index" % args.arch)
        m = get(REG % (args.repo, pick[0]["digest"]), token, accepts)
        data = json.loads(m.read())
    layers = data["layers"]
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"repo": args.repo, "digest": args.digest,
                   "config": data.get("config"), "layers": layers}, f, indent=1)
    print("manifest: %d layers, %.2f GB" %
          (len(layers), sum(l["size"] for l in layers) / 1e9))

    for i, l in enumerate(layers):
        d = l["digest"].removeprefix("sha256:")
        path = os.path.join(out, "layers", d[:16] + ".layer")
        if os.path.isfile(path) and os.path.getsize(path) == l["size"]:
            print("[%2d/%d] present %s" % (i + 1, len(layers), d[:12]))
            continue
        print("[%2d/%d] fetch  %s  %.0f MB" %
              (i + 1, len(layers), d[:12], l["size"] / 1e6), flush=True)
        r = get(BLOB % (args.repo, l["digest"]), token)
        got = sha256_stream(r, path + ".part")
        if got != d:
            os.remove(path + ".part")
            sys.exit("layer %s digest mismatch: %s" % (d[:12], got))
        os.replace(path + ".part", path)
    print("all layers fetched and digest-verified")

    if not args.extract:
        return 0

    rootfs = os.path.join(out, "rootfs")
    os.makedirs(rootfs, exist_ok=True)
    for i, l in enumerate(layers):
        d = l["digest"].removeprefix("sha256:")
        path = os.path.join(out, "layers", d[:16] + ".layer")
        mt = l.get("mediaType", "")
        print("extract %d/%d %s" % (i + 1, len(layers), mt), flush=True)
        if "zstd" in mt:
            cmd = ["tar", "--zstd", "-xf", path, "-C", rootfs]
        elif "gzip" in mt:
            cmd = ["tar", "-xzf", path, "-C", rootfs]
        else:
            cmd = ["tar", "-xf", path, "-C", rootfs]
        subprocess.run(cmd, check=True)
    print("rootfs extracted to", rootfs)

    # record the engine interpreter: the python3.x whose dist-packages
    # contains vllm (Debian images put it under /usr, pip images under
    # /usr/local)
    interp = None
    for prefix in ("usr", "usr/local"):
        libdir = os.path.join(rootfs, prefix, "lib")
        if not os.path.isdir(libdir):
            continue
        for d in sorted((x for x in os.listdir(libdir)
                         if x.startswith("python3.")), reverse=True):
            if os.path.isdir(os.path.join(libdir, d, "dist-packages", "vllm")):
                for cand in ("usr/bin", "usr/local/bin"):
                    binp = os.path.join(rootfs, cand, d)
                    if os.path.exists(binp):
                        interp = (d, binp)
                        break
                break
        if interp:
            break
    if not interp:
        sys.exit("no python with a vllm dist-package found in the rootfs")
    r = subprocess.run([interp[1], "-c", "import vllm; print(vllm.__version__)"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("recorded interpreter cannot import vllm:\n" + r.stderr)
    with open(os.path.join(out, "python"), "w") as f:
        f.write(interp[1] + "\n")
    print("engine interpreter: %s (%s) | vllm %s" %
          (interp[1], interp[0], r.stdout.strip()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
