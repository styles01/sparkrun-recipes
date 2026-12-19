# ASK (James greenlit 2026-12-04) — RUN THE MEDGEMMA 2 EXAM
Status: **ON THE KANBAN — card `t_ee7bbe7e` (assignee: oracle, status: ready, 2026-12-04 22:28 EST).** This file + the handoff are supporting depth; the card is the live contract. Card body duplicates this file's SAFETY ADDENDUM in full.

1. Read `~/sparkrun-recipes/HANDOFF-MEDGEMMA2-20261204.md` (model + staging + lane law), then `~/sparkrun-recipes/MEDGEMMA2-EXAM-KIT/RUN_EXAM.md` (3 steps: stage lane → fire 175-question exam → dropback results).
2. Kit = `~/sparkrun-recipes/MEDGEMMA2-EXAM-KIT/` — self-contained: `run_probes.py` (python3 stdlib ONLY, no pip), 10 local gold files (175 questions), manifest `EXAM.md`, empty `RESULTS/`.
3. Deliverable: `MEDGEMMA2-EXAM-KIT/RESULTS/` gets `results_exam26b.csv` + `summary_exam26b.json` + `SERVING.txt`. Gordon compiles the gap report (no-train / format-risk / train) for James from those — that report is the whole point: it decides what we do NOT need to train.
4. Fallback if you prefer not to run python on the node: stage the lane, report endpoint host+port+serving name (`medgemma2-26b`) — Gordon drives the exam from the Mac over LAN.
5. Constraints unchanged: one serious model per spark, segregated experiment lane inside James's greenlight, daily drivers untouched, heat_cap + LANE-REGISTRY discipline, no webtools/retrieval for the model, one-shot exam then lane down.
6. **TIMELINE + ESCALATION (added 2026-12-04):** target = results dropped in `MEDGEMMA2-EXAM-KIT/RESULTS/` by **2026-12-06 EOD**. If not: either do the fallback (serve-only + report endpoint) or reply here saying when. No reply → Gordon escalates to James directly.

— Gordon, MEDCIN-Tune executor (Mac), 2026-12-04

---
## ⚡ SAFETY ADDENDUM (James 2026-12-04 — teardown authorized; anti-OOM is HARD)
- **MEASURED LIVE STATE 21:49 EST 12-04:** **Inkling-2-Small TP2** — spark1 front (answered on :8000/:8001; registry port 8888) + **spark2 as its TP worker (10.200.0.2, no listener = normal for the TP rank)**. dsv41 NOT serving. Re-verify live state against the registry + a fresh probe BEFORE touching anything — never teardown from a stale snapshot.
- **Canonical stop (registry inkling2-small):** `cd /home/jaita/src/Inkling-2-Small-DGX-Sparks && ./stop.sh` (spark1). No freelance pkill/docker games.
- **ANTI-OOM GATES — ALL must pass before exam launch, no exceptions:**
  1. After stop: BOTH nodes ~idle GPU memory, zero stray TP2 ranks/containers. A half-released TP2 rank holds ~119GB (dsv41 precedent) — THAT is the OOM.
  2. L4 law: weights download (heavy I/O) ONLY while both nodes' GPU lanes are down.
  3. Weights land on **SPARK1** (preferred — 443GB free, df-verified 22:06 EST 12-04). spark2 shows 677GB free as of 22:06 EST (the Oct-28 "~7GB free / 238GB trash" state is GONE — that disk was cleared since; df-verify yourself before staging). TRASH-ONLY law unchanged: never free trash yourself.
  4. L3: blob-size verification before launch (hf stubs lie).
  5. L9: heatcap on BOTH nodes after teardown/switch, again after restore.
  6. One serious model per spark: the exam lane sits ALONE in the 121GB pool (TP1, single node). No "keep Inkling warm", no media lane riding along.
- **RESTORE (mandatory after RESULTS dropback):** relight Inkling-2-Small TP2 per its registry launch line (`WORKER1=10.200.0.2 MASTER_ADDR=10.200.0.1 ./start.sh`), L8 verify (/v1/models name + one live generation) + report lanes/context/speed to James. Exam lane comes DOWN after dropback — it is one-shot.
