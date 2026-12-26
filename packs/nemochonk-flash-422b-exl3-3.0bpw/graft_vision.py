#!/usr/bin/env python3
"""
Graft the official Mistral vision tower onto the NemoChonk-Flash-422B EXL3 3.0bpw pack.

Why: Mia-AiLab's NemoChonk-Flash-422B-A24B-Preview EXL3 3.0bpw pack ships text-only
(no vision tensors, no `vision_encoder` block in params.json) while the unquantized
release `mistralai/NemoChonk-Flash-422B-A24B-Preview` (@5941d164b2d55751022d52304750b9878eafac29)
carries a full Pixtral-family vision tower: 276 BF16 tensors, 3,394,281,472 B payload,
all inside `consolidated-00013-of-00013.safetensors`.

What this script does (idempotent):
  1. Reads the release shard-13 header, locates the 276 tower tensors
     (names starting with `vision_encoder.` / `patch_merger.` / `pre_mm_projector_norm.` /
     `vision_language_adapter.`).
  2. Range-downloads each tensor's exact byte span from the release (HTTP 206), no
     full-file download, and writes `vision-tower.safetensors` into the pack dir.
  3. Merges the release `params.json` `vision_encoder` block into the pack's
     `params.json`.
  4. Extends the pack `model.safetensors.index.json` weight_map with the 276 new
     tensors and sets `metadata.total_size` to the recomputed payload total
     (index declares payload bytes; a stale total makes loaders refuse the pack).

The tower stays BF16 in the pack. Engines that quantize in RAM (HyperFlare m5-flash:
NVFP4 tower at load) must load it with the BF16/qualified path — in-memory NVFP4 tower
+ NVFP4 activation kernels on DGX Spark GB10 collapses features (structure reads as
black). See sparkrun-recipes docs + T44/T45/T46 receipts for the full saga.

Usage:
  python3 graft_vision.py --pack /path/to/nemochonk-flash-422b-exl3-3.0bpw \
      [--release mistralai/NemoChonk-Flash-422B-A24B-Preview \
       --revision 5941d164b2d55751022d52304750b9878eafac29]

Originals of every touched pack file are moved to <pack>/.vision-graft-backup/.
Verified 2026-12-25 (aitamedia): cat/red-square/stripes probes all correct after graft.
"""
import argparse
import json
import shutil
import struct
import urllib.request
from pathlib import Path

PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.",
            "vision_language_adapter.")
RELEASE = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
REVISION = "5941d164b2d55751022d52304750b9878eafac29"


def url(release: str, revision: str) -> str:
    return (f"https://huggingface.co/{release}/resolve/{revision}/"
            "consolidated-00013-of-00013.safetensors")


def fetch_range(args, start, end):
    req = urllib.request.Request(url(args.release, args.revision),
                                 headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        code = r.headers.get("Content-Range", "")
        # verify the server honored the range BEFORE pulling the payload;
        # a server that ignores Range would otherwise stream multi-GB shards.
        want = f"bytes {start}-{end}"
        assert code.startswith(want), f"server ignored Range header: {code!r}"
        data = r.read()
    assert len(data) == end - start + 1, (len(data), end - start + 1)
    assert code.startswith("bytes "), code
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--release", default=RELEASE)
    ap.add_argument("--revision", default=REVISION)
    args = ap.parse_args()

    pack = Path(args.pack).expanduser().resolve()
    backup = pack / ".vision-graft-backup"
    backup.mkdir(exist_ok=True)

    # 1. release header -> tower tensor table
    print("reading release header ...")
    head = fetch_range(args, 0, 4_000_000 - 1)
    n, = struct.unpack("<Q", head[:8])
    hdr = json.loads(head[8:8 + n])
    base = 8 + n
    tower = {k: v for k, v in hdr.items()
             if isinstance(v, dict) and "data_offsets" in v
             and any(k.startswith(p) for p in PREFIXES)}
    assert len(tower) == 276, f"expected 276 tower tensors, got {len(tower)}"
    payload_total = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in tower.values())
    print(f"tower tensors: {len(tower)}  payload: {payload_total:,} B")

    # 2. build vision-tower.safetensors from ranged fetches
    tower_path = pack / "vision-tower.safetensors"
    if not tower_path.exists():
        blob = bytearray()
        meta = {}
        for name in sorted(tower):
            s, e = tower[name]["data_offsets"]
            blob += fetch_range(args, base + s, base + e - 1)
            meta[name] = {"dtype": "BF16", "shape": tower[name]["shape"],
                          "data_offsets": [len(blob) - (e - s), len(blob)]}
        hj = json.dumps(meta, separators=(",", ":")).encode()
        hj += b" " * ((8 - (8 + len(hj)) % 8) % 8)
        tower_path.write_bytes(struct.pack("<Q", len(hj)) + hj + bytes(blob))
        print(f"wrote {tower_path} ({tower_path.stat().st_size:,} B)")
    else:
        print("tower file already present; keeping it")

    # 3. params.json vision block
    pj = pack / "params.json"
    if not (backup / "params.json").exists():
        shutil.copy2(pj, backup / "params.json")  # keep the pristine original
    pack_params = json.loads(pj.read_text())
    rl = json.loads(urllib.request.urlopen(
        f"https://huggingface.co/{args.release}/resolve/{args.revision}/params.json",
        timeout=60).read())
    assert "vision_encoder" in rl, "release params.json lacks vision_encoder"
    pack_params["vision_encoder"] = rl["vision_encoder"]
    pj.write_text(json.dumps(pack_params))
    print("params.json: vision_encoder merged")

    # 4. index.json weight_map + recomputed total_size
    ij = pack / "model.safetensors.index.json"
    if not (backup / "model.safetensors.index.json").exists():
        shutil.copy2(ij, backup / "model.safetensors.index.json")
    idx = json.loads(ij.read_text())
    wm = idx["weight_map"]
    for name in tower:
        wm[name] = "vision-tower.safetensors"
    total = 0
    for fname in sorted(set(wm.values())):
        fp = pack / fname
        hh = fp.read_bytes()
        hn, = struct.unpack("<Q", hh[:8])
        entries = json.loads(hh[8:8 + hn])
        entries = entries["weight_map"] if "weight_map" in entries else entries
        for v in entries.values():
            if isinstance(v, dict) and "data_offsets" in v:
                total += v["data_offsets"][1] - v["data_offsets"][0]
    idx["metadata"]["total_size"] = total
    ij.write_text(json.dumps(idx))
    print(f"index: +{len(tower)} entries, total_size recomputed = {total:,}")
    print("DONE — rebuild the serving core to pick up vision.")


if __name__ == "__main__":
    main()
