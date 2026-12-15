#!/usr/bin/env python3
"""Minimal Hugging Face file fetcher (stdlib only — no huggingface_hub needed).

usage:
  hf_fetch.py tree  <repo> <revision> <dst-dir>          # every file EXCEPT *.safetensors
  hf_fetch.py files <repo> <revision> <dst-dir> <path> [path ...]

Resolves LFS pointers automatically (HTTP redirect to the CDN). A token is
read from --token or $HF_TOKEN when present (not required for public repos;
unauthenticated downloads are rate-limited). Partial files land in *.part
and are renamed only when complete, so an interrupted run is resumable.
"""
import json
import os
import sys
import urllib.request


def get(url, token=None, timeout=60):
    headers = {"User-Agent": "qwen4-35b-a3b-4x-install/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def fetch(repo, rev, path, dst_dir, token=None):
    dst = os.path.join(dst_dir, path)
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        # verify against the CDN's reported size when possible
        try:
            r = get(f"https://huggingface.co/{repo}/resolve/{rev}/{path}", token)
            want = int(r.headers.get("Content-Length") or 0)
            r.close()
            if want and os.path.getsize(dst) == want:
                print(f"  = {path} (present, {os.path.getsize(dst) // (1 << 20)} MiB)")
                return
        except Exception:
            pass
    tmp = dst + ".part"
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with get(f"https://huggingface.co/{repo}/resolve/{rev}/{path}", token) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            b = r.read(1024 * 512)
            if not b:
                break
            f.write(b)
            done += len(b)
            if total:
                print(f"\r  {path}: {done / 1e9:8.2f}/{total / 1e9:.2f} GB", end="", flush=True)
    print()
    os.replace(tmp, dst)
    print(f"  + {path} ({os.path.getsize(dst) // (1 << 20)} MiB)")


def tree_files(repo, rev, token=None):
    with get(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true", token) as r:
        entries = json.loads(r.read().decode())
    paths = [e["path"] for e in entries if e.get("type") == "file" and not e["path"].endswith(".safetensors")]
    if not paths:
        sys.exit(f"no non-safetensors files listed for {repo}@{rev}")
    return paths


def main():
    args = sys.argv[1:]
    token = os.environ.get("HF_TOKEN", "")
    if "--token" in args:
        i = args.index("--token")
        token = args[i + 1]
        del args[i : i + 2]
    mode, repo, rev, dst = args[0], args[1], args[2], args[3]
    if mode == "tree":
        for p in tree_files(repo, rev, token):
            fetch(repo, rev, p, dst, token)
    elif mode == "files":
        if len(args) < 5:
            sys.exit("files mode needs at least one path")
        for p in args[4:]:
            fetch(repo, rev, p, dst, token)
    else:
        sys.exit(__doc__)
    print(f"done: {repo}@{rev} -> {dst}")


if __name__ == "__main__":
    main()
