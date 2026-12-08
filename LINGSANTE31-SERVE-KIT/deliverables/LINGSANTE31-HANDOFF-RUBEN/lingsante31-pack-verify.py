#!/usr/bin/env python3
# lingsante31-pack-verify.py — size-verify fetched official pack vs HF manifest (+ config diff)
import json, os, sys, hashlib

PACK = "/home/jaita/MODELS/lingsante31-airvl-official"
MAN = "/home/jaita/ling31-manifest.json"
CONF_REF = "/home/jaita/ling31-official-config-reference.json"

d = json.load(open(MAN))
want = {}
for s in d.get("siblings", []):
    f = s.get("rfilename")
    if f:
        want[f] = s.get("size") or (s.get("lfs") or {}).get("size") or 0
have = {}
for root, _, files in os.walk(PACK):
    for f in files:
        p = os.path.join(root, f)
        have[os.path.relpath(p, PACK).lstrip("./")] = os.path.getsize(p)

missing = sorted(set(want) - set(have))
extra = sorted(f for f in set(have) - set(want) if not f.startswith('.cache/'))
size_bad = sorted(f for f in set(have) & set(want) if have[f] != want[f])

print(f"manifest files: {len(want)}   on-disk: {len(have)}")
print(f"missing: {len(missing)}  {missing[:6]}")
print(f"extra:   {len(extra)}  {extra[:6]}")
print(f"size mismatches: {len(size_bad)}  {size_bad[:5]}")

total = sum(have[f] for f in have if f.endswith('.safetensors'))
print(f"safetensors bytes: {total:,}  (manifest expected: {sum(v for k, v in want.items() if k.endswith('.safetensors')):,})")

ok_cfg = None
if os.path.exists(os.path.join(PACK, "config.json")) and os.path.exists(CONF_REF):
    a = open(os.path.join(PACK, "config.json"), "rb").read()
    b = open(CONF_REF, "rb").read()
    try:
        same = json.loads(a) == json.loads(b)
    except Exception:
        same = a == b
    ok_cfg = same
    print(f"config.json == official reference: {same}")

rev = open("/home/jaita/ling31-fetch.rev").read().strip() if os.path.exists("/home/jaita/ling31-fetch.rev") else "?"
print(f"pinned HF rev: {rev}")

bad = missing or extra or size_bad or (ok_cfg is False)
print("VERIFY:", "PASS" if not bad else "FAIL")
sys.exit(1 if bad else 0)
