#!/usr/bin/env python3
"""verify_arena_recipe.py — GOLD gate v2.3 (2026-12-20; adversarial page-diff audit pass).

v2.2: +prose-header invariant 7b (top-level description + metadata.description).
v2.3: name casing, email leakage, floating container tags, defaults pollution scrub,
depth-fit, command templating, created/updated/author, model_revision, kv truth.
"""
import re, sys, yaml
from pathlib import Path
def fail(msg):
    print(f"✗ FAIL: {msg}"); print("✗ Submission BLOCKED."); sys.exit(1)
def main():
    ref = sys.argv[1]
    print("=== ARENA RECIPE GATE v2.3 (gold) ==="); print(f"Recipe ref: {ref}")
    if ref.startswith("/") or ref.endswith(".yaml"):
        fail(f"'{ref}' is a bare path; must be a REGISTERED @org/name recipe.")
    cache = Path.home() / ".cache/sparkrun/registries"
    name = ref[1:].split("/",1)[1] if ref.startswith("@") else None
    org = ref[1:].split("/",1)[0] if ref.startswith("@") else "styles01"
    found, path = False, None
    if name:
        for sd in [cache/org/"recipes", cache/org]:
            p = sd/f"{name}.yaml"
            if p.is_file(): found, path = True, p; break
    if not found:
        fail(f"recipe {ref} not registered under {cache}.")
    print(f"  recipe: {path}")
    try:
        doc = yaml.safe_load(path.read_text())
    except Exception as e:
        fail(f"yaml parse: {e}")
    text = path.read_text()
    # 1 model — a local pack path is accepted IF the display contract declares the HF id
    model = doc.get("model","")
    disp_id = str((doc.get("metadata") or {}).get("display_model_id","") or "")
    if re.match(r"^/", str(model)):
        if not disp_id:
            fail("local-path launch model requires metadata.display_model_id (the public HF id the arena shows)")
        if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", disp_id):
            fail(f"display_model_id '{disp_id}' not an HF org/name id")
        print(f"  model: local pack path + display_model_id {disp_id}  OK")
    elif not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", str(model)):
        fail(f"model '{model}' not an HF org/name id")
    # 3 resolved path
    if "resolved_model_path" in text: fail("recipe contains resolved_model_path")
    # 4 runtime
    rt = str(doc.get("runtime","")).strip()
    VALID = {"vllm","vllm-distributed","vllm-ray","sglang","ds4-cuda","tensorfold","atlas","tokenary","llama-cpp","sglang-vllm","sparkinfer","flare","tandemengine"}
    if rt not in VALID:
        fail(f"runtime '{rt}' not recognized")
    # 5 container
    raw_c = doc.get("container", "")
    c = "" if raw_c is None else str(raw_c).strip()
    if rt == "tandemengine" and not c:
        print("  container: none — native-engine install.sh route (v0.23.1 pin), no public image exists. OK (named finding).")
    elif not c or c.startswith("/") or ":" not in c:
        fail(f"container '{c}' invalid")
    else:
        repo = c.split(":")[0]
        tag = c.rsplit(":",1)[1]
        if tag.startswith("sha256:"): tag = "digest"
        # 7c-legacy: estate-local named build tags (no registry org, e.g. dsv41-serve:v6-ablitp)
        # are acceptable when immutable — the page freezes the name verbatim; a WARN notes
        # publishing to ghcr. Only floating tags block (LFM3-VL 'nightly' lesson).
        if "/" not in repo:
            if re.match(r"^(latest|dev|nightly|main|base|local)$", tag) or not tag:
                fail(f"container '{c}' local-only with a floating/unset tag — publish to a registry or pin a named immutable build tag")
            print(f"  container: estate-local named build '{tag}' — OK (publish to ghcr recommended; page freezes the name)")
        elif tag in ("local","dev","nightly","latest","main","base"):
            fail(f"container tag '{tag}' floats/immature — pin to a digest or an immutable named tag (frozen forever on the public page; our old LFM3-VL locked 'nightly' in).")
    print(f"  model {model} | runtime {rt} | container {c}  OK")
    # 6 recipe_version — 2 (canonical) or 4 (legacy sparkrun-native schema, e.g. the
    # DS TP2 lane recipes; sparkrun 0.4.4 validates v4 recipes at submission — proven
    # by the ablit fire's plugin validation). Anything else blocks.
    if str(doc.get("recipe_version","")) not in ("2","4"):
        fail(f"recipe_version must be 2 or 4, got {doc.get('recipe_version')}")
    # 7 display metadata
    md = doc.get("metadata") or {}
    req_display = ["model_url","model_params","model_dtype","quant_bits","kv_dtype","num_layers","head_dim"]
    missing = [k for k in req_display if k not in md]
    if missing: fail("metadata missing display fields: " + ", ".join(missing) + " — the arena page renders these; competitors' pages show them, ours must too.")
    print(f"  display metadata full set  OK ({len(req_display)} fields)")
    # 7b prose header (gold v2.2, lesson sub1797730161589): top-level description ONLY
    # renders the prose paragraph above Quick Info (page-diff proof: metadata.description
    # does NOT); the page is FROZEN at upload.
    top_desc = str(doc.get("description", "") or "").strip()
    if len(top_desc) < 80:
        fail(f"top-level 'description:' missing or too short ({len(top_desc)} chars) — the arena page's prose header renders from it and the page is FROZEN at upload. Write a real pack story (arch, quant, kv, ctx, serving image, measured headline numbers).")
    if "description" not in md:
        fail("metadata.description missing — carry description in BOTH positions; belt and braces.")
    print(f"  prose header OK (top-level {len(top_desc)} chars + metadata.description)")
    # 7c name casing (12/20 audit: leaderboard reads name verbatim; our medgemma is the
    # only mixed-case mess in the top-40 rows)
    nm = str(doc.get("name","")).strip()
    if not re.match(r"^[A-Z][A-Za-z0-9._-]*$", nm):
        fail(f"name must be ProperCase — the leaderboard renders it verbatim: '{nm}'")
    print(f"  name case OK ('{nm}')")
    # 7d no bracketed emails in PUBLIC metadata (12/20 audit: frozen on our nanbeige page)
    if re.search(r"<[^>]*@[^>]*>", text):
        fail("bracketed email in public metadata (frozen verbatim) — use a plain handle like 'maintainer: styles01'")
    # 7e1 display_model_id (guard display-carry contract, 12/21): recipes whose launch
    # model is a local pack path MUST declare the public HF id the arena should show.
    if re.match(r"^/", str(doc.get("model",""))) and "display_model_id" not in (md or {}):
        fail("local-path model without metadata.display_model_id — the post-clobber display-carry cannot rewrite the token, and the page would freeze showing a local path")
    # 7e created/updated/author — OPTIONAL (Drew-gold pattern carries NONE; medgemma-style
    # dating is allowed but internal bookkeeping keys just expose in the YAML block)
    for k in ("author","created","updated"):
        if k in md: print(f"  metadata.{k}: '{md[k]}' (optional key present)")
    # 8 served name rule
    served = str((doc.get("defaults") or {}).get("served_model_name", ""))
    if served and served != model:
        fail(f"served_model_name '{served}' != model '{model}' — warmup 404 trap. Serve under the full HF id.")
    if not served and "{served_model_name}" not in text:
        print("  served name: none set (llama-benchy will use model id)")
    elif served == model or "{served_model_name}" in text: print("  served name OK (full HF id)")
    # 9 TG rule
    for tg in re.finditer(r"tg:\s*\[([^\]]*)\]", text):
        vals = [int(x.strip()) for x in tg.group(1).split(",") if x.strip().isdigit()]
        if vals and 400 in vals:
            fail(f"tg {vals} contains 400 — the unrankable tg (16/16 of ours unranked). Use the official profile tg=[128].")
    # 10 local paths anywhere suspicious
    for pat in ("/home/jaita/", "/root/", "/tmp/", "scratch/"):
        for key in ("model","hf_model","container","served_model_name"):
            v = str(md.get(key,"")) + str(doc.get(key,""))
            if pat in v: fail(f"{key} contains local path marker '{pat}': {v[:80]}")
    # 10b defaults pollution (12/20 audit: _prepared_* / local model paths frozen public)
    dft = doc.get("defaults") or {}
    for k in list(dft):
        if k.startswith("_prepared_"):
            fail(f"defaults.{k} is runner-injected and must never ship in the published recipe")
        if k in ("model","revision") and str(dft[k]).startswith("/"):
            fail(f"defaults.{k} is a local cache path — the runner injects it at serve time; remove it")
    # 11 HF_HUB_OFFLINE in env
    env = doc.get("env") or {}
    if "HF_HUB_OFFLINE" in env: fail("HF_HUB_OFFLINE in recipe env — TensorFold skips weight resolution on it; sparkrun cache layer handles offline. Remove it.")
    # 12 spec decode presence
    if re.search(r"--speculative-config", text):
        print("  spec-decode: --speculative-config in command block  OK")
    elif str(md.get("no_drafter","")).lower() in ("true","1"):
        print("  spec-decode: none — metadata declares no_drafter  (acceptable with named finding)")
    else:
        print("  spec-decode: NOT in command block — confirm drafter absence in metadata (no_drafter: true) OR add speculative config. WARN (non-blocking).")
    # 12b command templating (12/20 audit: medgemma hard-coded; best-in-class templated)
    cmd = str(doc.get("command") or "")
    if cmd and "{model}" not in cmd:
        fail("command block hard-codes the model — template {model} (+ {port}/{tensor_parallel}) so the published recipe runs as-is")
    # 13 depth fit (12/20 audit: medgemma 32k cap → 4 empty deep cells, unrankable)
    mml = int((doc.get("defaults") or {}).get("max_model_len") or 0)
    cap = int(md.get("model_max_len") or 0)
    if mml and mml < 100000 and not (cap and cap >= 100000):
        fail(f"defaults.max_model_len {mml} < 100000 — the grid serves d100000 cells; a shorter serve yields empty cells (MedGemma 12/05 lesson). Serve >= 100000 or document a REAL model_max_len cap.")
    # 14 model_revision parity (audit: best-in-class pages carry it top-level)
    top_rev = str(doc.get("model_revision","") or "").strip()
    dft_rev = str(dft.get("model_revision","") or "").strip()
    if top_rev and dft_rev and top_rev != dft_rev:
        fail(f"model_revision mismatch: top-level {top_rev} vs defaults {dft_rev}")
    if top_rev or dft_rev:
        print(f"  model_revision OK ({top_rev or dft_rev})")
    else:
        print("  model_revision: unset — WARN (best-in-class pages carry the pack revision; add top-level at staging)")
    # 15 kv truth (12/20 audit: medgemma declares kv fp8 but serves auto/bf16)
    kcd = str(dft.get("kv_cache_dtype","auto"))
    kvd = str(md.get("kv_dtype",""))
    if kvd == "fp8" and kcd in ("auto",""):
        print("  kv WARNING: metadata kv_dtype fp8 but defaults.kv_cache_dtype auto — fix the lie (medgemma lesson) or set kv_cache_dtype: fp8.")
    print(""); print("✔ PASS (gold v2.3) — submission shape + display + prose header + hygiene verified."); sys.exit(0)
if __name__ == "__main__": main()
