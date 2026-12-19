#!/usr/bin/env python3
"""Boot-manifest writer (owner order #12, 2026-12-16).

Every lane boot/relight writes /home/jaita/lane-logs/current-boot-manifest.json:
the human pack name + sha short codes of WHAT is actually loaded, next to the
lane logs. sparkDash reads this file for the MODEL line so the dashboard shows
the pack identity, not a raw tree path (the same path has hosted different
packs over time).

Called from the canonical launcher (scripts/launch/dsv41_tp2.sh) after the
post-boot truth-check passes. Non-fatal by contract: a writer failure must
never fail a boot.

Input (either form):
  --pipe B64   base64 of  MODEL_DIR|SERVED|PORT|IMAGE|KV_BYTES|MAX_SEQS|MAX_LEN|UTIL|SPEC
  env          MODEL_DIR SERVED PORT IMAGE KV_BYTES MAX_SEQS MAX_LEN UTIL SPEC

Human identity comes from /home/jaita/lane-logs/pack-identity.json, keyed on
the first 12 hex of the pack's config.json sha256. On a miss the manifest
says UNVERIFIED-NAME and prints how to seed the map — it never invents a name.
A failed boot must not touch the manifest (launcher only calls us after the
truth-check passes, and we refuse if the HTTP lane does not answer).
"""

import argparse
import base64
import datetime
import fcntl
import glob
import hashlib
import json
import os
import sys
import urllib.request

LANE_LOGS = os.environ.get("LANE_LOGS", "/home/jaita/lane-logs")
MANIFEST = os.path.join(LANE_LOGS, "current-boot-manifest.json")
HISTORY = os.path.join(LANE_LOGS, "boot-manifest-history.jsonl")
IDENTIFY = os.path.join(LANE_LOGS, "pack-identity.json")
LOCK = os.path.join(LANE_LOGS, ".boot-manifest.lock")
LOG = os.path.join(LANE_LOGS, "boot-manifest-writer.log")


def log(msg):
    try:
        with open(LOG, "ab") as f:
            f.write(f"{datetime.datetime.now(datetime.timezone.utc).isoformat()} {msg}\n".encode())
    except OSError:
        pass


def utcnow_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha12(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:12]
    except OSError:
        return None


def tree_size(root):
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


def identity_for(cfg_sha):
    """Look up the human pack name for a config.json sha (prefix match OK)."""
    try:
        with open(IDENTIFY, encoding="utf-8") as f:
            table = json.load(f)
    except (OSError, ValueError):
        return None, None, None
    if not isinstance(table, dict) or not table:
        return None, None, None
    hit = table.get(cfg_sha)
    if not hit:
        for k, v in table.items():
            if cfg_sha and (cfg_sha.startswith(k) or k.startswith(cfg_sha)):
                hit = v
                break
    if not isinstance(hit, dict):
        return None, None, None
    return hit.get("human_name"), hit.get("short_label"), hit.get("source_repo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipe", help="base64 of MODEL_DIR|SERVED|PORT|IMAGE|KV_BYTES|MAX_SEQS|MAX_LEN|UTIL|SPEC")
    ap.add_argument("--boot-id", default=os.environ.get("BOOT_ID"))
    ap.add_argument("--lane", default=os.environ.get("LANE_NAME", "dsv41 :8000 spark1+spark2 TP2"))
    args = ap.parse_args()

    if args.pipe:
        try:
            fields = base64.b64decode(args.pipe).decode().split("|", 8)
        except Exception as exc:  # noqa: BLE001
            log(f"FATAL bad --pipe payload: {exc}")
            return 1
        if len(fields) != 9:
            log(f"FATAL bad --pipe: got {len(fields)} fields, want 9")
            return 1
        model_dir, served, port, image, kv_bytes, max_seqs, max_len, util, spec = fields
    else:
        model_dir = os.environ.get("MODEL_DIR", "")
        served = os.environ.get("SERVED", "")
        port = os.environ.get("PORT", "8000")
        image = os.environ.get("IMAGE", "")
        kv_bytes = os.environ.get("KV_BYTES", "")
        max_seqs = os.environ.get("MAX_SEQS", "")
        max_len = os.environ.get("MAX_LEN", "")
        util = os.environ.get("UTIL", "")
        spec = os.environ.get("SPEC", "")

    model_dir = os.path.realpath(model_dir) if model_dir else ""
    if not model_dir or not os.path.isdir(model_dir):
        log(f"FATAL model_dir missing: {model_dir!r}")
        return 1

    # Boot-time truth gate: refuse to certify a lane that is not answering.
    try:
        with urllib.request.urlopen(
            f"http://localhost:{port}/v1/models", timeout=10
        ) as r:
            on_wire = [m["id"] for m in json.load(r)["data"]]
    except Exception as exc:  # noqa: BLE001
        log(f"FATAL lane not answering on :{port}: {exc} — manifest NOT written/updated")
        return 1

    served_list = [s for s in served.split() if s] if served else []
    if served_list and not set(on_wire) >= set(served_list):
        log(f"FATAL served mismatch: requested {sorted(set(served_list))} on wire {sorted(on_wire)}")
        return 1

    cfg_sha = sha12(os.path.join(model_dir, "config.json")) or ""
    idx_candidates = sorted(
        glob.glob(os.path.join(model_dir, "*.index.json"))
    )
    idx_sha = sha12(idx_candidates[0]) if idx_candidates else None
    moe_sha = sha12(os.path.join(model_dir, "exl3_moe_plan.json"))

    human_name, short_label, source_repo = identity_for(cfg_sha)
    if not human_name:
        human_name = f"UNVERIFIED-NAME: {os.path.basename(model_dir)} (config sha {cfg_sha or '?'} — seed pack-identity.json, do NOT trust the dir name)"
        short_label = None
        log(f"WARN no pack-identity.json entry for config sha {cfg_sha}")

    mode_bits = []
    if spec.strip() in ("", "''", '""'):
        mode_bits.append("eager+nospec")
    else:
        try:
            sp = json.loads(spec)
            k = (
                sp.get("num_speculative_tokens")
                if isinstance(sp, dict)
                else None
            )
            mode_bits.append(f"spec={k}" if k is not None else "spec=on")
        except ValueError:
            mode_bits.append("spec=on")

    manifest = {
        "boot_id": args.boot_id or f"boot-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "boot_time_utc": utcnow_iso(),
        "written_utc": utcnow_iso(),
        "lane": args.lane,
        "model": {
            "human_name": human_name,
            "short_label": short_label or os.path.basename(model_dir),
            "serving_path": model_dir,
            "source_repo": source_repo,
            "tree_size_bytes": tree_size(model_dir),
            "sha": {
                **({"config.json": cfg_sha} if cfg_sha else {}),
                **({"model.safetensors.index.json": idx_sha} if idx_sha else {}),
                **({"exl3_moe_plan.json": moe_sha} if moe_sha else {}),
            },
        },
        "engine": {
            "image": image or None,
            "mode": "+".join(mode_bits),
            "kv_bytes": int(kv_bytes) if str(kv_bytes).strip().isdigit() else kv_bytes or None,
            "max_seqs": int(max_seqs) if str(max_seqs).strip().isdigit() else max_seqs or None,
            "max_len": int(max_len) if str(max_len).strip().isdigit() else max_len or None,
            "util": float(util) if str(util).replace(".", "", 1).isdigit() else util or None,
        },
        "served_names": on_wire,
        "notes": "Written at boot by scripts/launch/dsv41_tp2.sh after TRUTH-CHECK OK (owner order #12).",
    }

    os.makedirs(LANE_LOGS, exist_ok=True)
    with open(LOCK, "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        tmp = MANIFEST + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
            f.write("\n")
        os.replace(tmp, MANIFEST)
        try:
            with open(HISTORY, "a", encoding="utf-8") as f:
                f.write(json.dumps(manifest) + "\n")
        except OSError:
            pass

    log(f"OK boot_id={manifest['boot_id']} model={manifest['model']['human_name']} shas={manifest['model']['sha']}")
    print(f"boot-manifest: OK {MANIFEST} ({human_name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
