#!/usr/bin/env python3
# prime_lingsante31_hub.py — prime spark1 hub cache from the verified local OFFICIAL pack
# (offline priming procedure, skill spark-arena-submission-gate; blobs = real files named by etag,
#  snapshot symlinks, refs/main = real head rev). Hardlink source: jaita-owned pack files.
import json, os, urllib.request, sys, hashlib

REPO = "inclusionAI/LingSante-3.1-air-VL-MXFP4"
REV = open("/home/jaita/ling31-fetch.rev").read().strip()
PACK = "/home/jaita/MODELS/lingsante31-airvl-official"
HUB = "/home/jaita/.cache/huggingface/hub"
REPO_DIR = os.path.join(HUB, "models--inclusionAI--LingSante-3.1-air-VL-MXFP4")
BLOBS = os.path.join(REPO_DIR, "blobs")
SNAP = os.path.join(REPO_DIR, "snapshots", REV)
REFS = os.path.join(REPO_DIR, "refs")

os.makedirs(BLOBS, exist_ok=True)
os.makedirs(SNAP, exist_ok=True)
os.makedirs(REFS, exist_ok=True)
open(os.path.join(REFS, "main"), "w").write(REV)

api = json.load(urllib.request.urlopen(
    f"https://huggingface.co/api/models/{REPO}?blobs=true", timeout=60))

linked, needs_head = 0, []
problems = []
snap_links = {}
for s in api.get("siblings", []):
    f = s.get("rfilename")
    if not f:
        continue
    src = os.path.join(PACK, f)
    if not os.path.exists(src):
        problems.append(f"pack missing {f}")
        continue
    lfs = s.get("lfs") or {}
    if lfs.get("oid"):
        etag = lfs["sha256"]
    else:
        needs_head.append(f)
        continue
    blob = os.path.join(BLOBS, f"sha256-{etag}")
    if not os.path.exists(blob):
        try:
            os.link(src, blob)
        except OSError:
            ok = os.path.exists(blob) and os.path.getsize(blob) == os.path.getsize(src)
            if not ok:
                problems.append(f"cannot link {f}")
                continue
    rel = os.path.relpath(blob, os.path.join(SNAP, os.path.dirname(f) or "."))
    link = os.path.join(SNAP, f)
    os.makedirs(os.path.dirname(link) or SNAP, exist_ok=True)
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(rel, link)
    snap_links[f] = blob
    linked += 1

# small (non-LFS) files: etag via HEAD on resolve URL
sess_hdr = {"User-Agent": "prime-script"}
for f in needs_head:
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{f}"
    req = urllib.request.Request(url, headers=sess_hdr, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        etag = (r.headers.get("ETag") or "").strip('"')
        xle = r.headers.get("X-Linked-Etag")
        if xle:
            etag = xle.strip('"')
        else:
            etag = etag.split(":")[-1]  # strip optional "<sha>:" prefix
    src = os.path.join(PACK, f)
    blob = os.path.join(BLOBS, f"sha256-{etag}" if len(etag) == 64 else etag)
    if not os.path.exists(blob):
        try:
            os.link(src, blob)
        except OSError as e:
            problems.append(f"cannot link small {f}: {e}")
            continue
    rel = os.path.relpath(blob, os.path.join(SNAP, os.path.dirname(f) or "."))
    link = os.path.join(SNAP, f)
    os.makedirs(os.path.dirname(link) or SNAP, exist_ok=True)
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(rel, link)
    linked += 1

print(f"linked/snapshotted files: {linked}")
if problems:
    print("PROBLEMS:", problems)
    sys.exit(1)

# resolve-proof: config.json + one big shard, offline-style stat through snapshots
def resolvable(f):
    p = os.path.join(SNAP, f)
    if os.path.islink(p) and os.path.exists(os.path.realpath(p)):
        return os.path.getsize(os.path.realpath(p))
    return None

s = resolvable("config.json")
print("config.json resolves:", s, "bytes")
s2 = resolvable("model-00001-of-00050.safetensors")
print("00001 resolves:", s2, "bytes")
ok = s and s2
print("PRIME:", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
