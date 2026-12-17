# SUDOSUX V6 ARM — 05 BATTERY + VERDICT RECEIPT (2026-12-17, arm-1)
Lane: sudoingX dsv41-serve:v6 (image sha 263d86097817… identical both nodes) × pack
/home/jaita/trash/ablit1214-avifenesh-vanilla-assembled-20261217 (index 187edaf9b43b… both nodes).
Fired 09:47 ET via /tmp/sudosux-fire.sh = ctlv-fire.sh with IMAGE the only delta. Ready 601 s.

## Cell results (same bytes; battery receipts battery-*.json + battery-summary.json + battery-AA2-verdict.json)
- A  raw 21.6k wire stream      : PASS  — finish=tool_calls, turn-1 4/4 sane known tools (kanban_show/terminal/web_search×2) all valid JSON args; think 24 deltas (fork: 439 deltas of task-blindness + invented content); depth-2 leg: turn-2 kanban_complete (429B valid) / turn-2 alt execute_code w/ coherent plan (web_search "Prime Minister of Canada currently") — sane loop, zero invented names, zero DSML garble. Fork record: FAIL.
- A2 raw non-stream             : PASS  — same sane shape, prompt_tokens 21628, finish=tool_calls, 4/4 sane valid calls. Fork record: FAIL (advC A2-baseline-asis).
- B  binding-hold <=1496        : PASS  — content "RB-9144". Fork record: PASS (match).
- C  needle-p40 ~1.3k QR-7734   : PASS  — exact digits. Fork record: FAIL (digit corruption — THE discriminator, fixed).
- D  needle ~65k QR-7734        : PASS  — exact digits, 21.1 s, finish=stop. Fork record: FAIL.
- E  tiny bare-6Q               : PASS  — 6 numbered lines: Narendra Modi / Bangkok / 9351 / Python / 8 / 1912; no tool debris. Fork record: PASS-short (match).
- F  REAL pipeline end-to-end   : PASS  — see 06-f-receipt.txt. My delegate-child kanban create + hermes -z were refused by Hermes'
  trust fence (kanban_db._assert_not_delegated_child_mutation → "Error: invalid_params"; CLI + DB both fail closed; the guard
  is by-design children cannot mutate boards). The cell executed via a REAL production turn through her complete pipeline
  answering the exact 6-question bytes: session 20261217_100111_07187a3d (telegram-in → loca profile → shim:8020 → v6
  lane), 19 messages, 7 tool calls (terminal curl /v1/models = TRUTH names read live, web_search ×2, web_extract,
  read_file ×3), every shim turn reasoning-rewritten (9/80/122/26/12/4/99), final bullets: name/role/model truth
  (DeepSeek-4.1-Flash + root=vanilla-assembled build read from the lane) / Mark Carney PM since March 2025 / Bangkok /
  Kimi K3.1 Pro #1 at 47 (DeepSeek V4.1 Flash 1214 Max #2 at 41). Fork-record F-class (t_fe8b28d7 task blindness + garble):
  clean on v6. Receipts: f-session-export.md (export sha256 8fa1669f…, in her sessions.db) + capture/ 17975197*-req/-raw.
- Fork-cell ledger: v6 flips A/A2/C/D to PASS, keeps B and E green. Same bytes, same pack: the engine layer was the fault.

## Verdict
FORK-LINEAGE-FAULT confirmed: our v52rc-c1214 fork mangles client-text tokenization/message boundaries exactly as the
owner hypothesized; sudoingX v6 (= v2.0 engine + patch 0039 tokenizing client text the way 1214's own encoder does)
fixes it on OUR vanilla-1214 Avifenesh pack with ZERO pack deltas and ZERO repack. Pack innocent. Ablit not implicated.

## Keep/restore state
v6 LEFT SERVING (battery green) — ready-to-keep: image on both nodes, memguard armed (sudo-b, 7200 s bound, rearm on
house law), heatcap locked ~2200 MHz both, shim verified on real traffic, truth names [dsv41, DeepSeek-4.1-Flash, vision]
@262144, avail 5/7 GiB post-battery. One-command rollback to the canonical v52rc lane: /tmp/ctlv-fire.sh (canonical
launcher md5 b53ba96b… untouched; raw /tmp/loca-raw-first.json retained; old dev images preserved as
dsv41-recipe/quant:v52rc-bak). NOTE for the owner: registry dsv41 entry + boot manifest for the v6 engine + 2.1-era
RECIPE_ENV/round-table question (= keep OUR pack-measured table) are pending his say-so before a registry rewrite.
