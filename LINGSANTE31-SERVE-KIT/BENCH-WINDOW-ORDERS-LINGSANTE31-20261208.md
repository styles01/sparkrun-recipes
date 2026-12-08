# BENCH WINDOW ORDERS — LingSante-3.1-air-VL arena submission (2026-12-08)
# Owner: "once you get it working set a cron for 15 mins later to run a full arena benchmark
# submission of sante vl — and after the submission runs keep serving sante." (05:46Z order.)
# Fire was requested ~15 min later => window opens 06:02Z. Read this file FIRST, then execute.

## STAGE (already done before this window — verify, do not redo)
- Lane verified + PASS sign-off (deleg_79fe0b78): serving `ling-sante31-airvl` @262144 on spark1 :8000
  (container ling-airvl, SGLang dev-Ling-3.0-flash-VL @20753cb4). L9 HEATCAP-DONE markers exist.
- Recipe @styles01/lingsante31-airvl-mxfp4-sglang REGISTERED on spark1
  (~/.cache/sparkrun/registries/styles01/recipes/) + validator PASS (exit 0):
  model = inclusionAI/LingSante-3.1-air-VL-MXFP4 (HF id), runtime sglang, container
  lmsysorg/sglang:dev-Ling-3.0-flash-VL (already pulled on box), served name = FULL HF ID (llama-benchy rule).
- Hub cache PRIMED from the verified local pack under the REAL rev be6dd273 (68/68 files, blobs =
  real files, snapshot symlinks resolve; probe script /home/jaita/prime_lingsante31_hub.py = PRIME OK).
- Load skills first: spark-arena-submission-gate + spark-lanes.

## EXECUTE (in order)
1. Pre-fire box check (skill law): curl :8000/v1/models answers ling-sante31-airvl (the pilot lane
   sparkrun will tear down itself); docker ps shows ling-airvl free of extra ranks; free -g sane.
   GPU clocks <=2200 confirmed. If NOT: STOP, report, relight lane per launcher, no bench.
2. FIRE detached ON spark1 (PATH fix mandatory — uvx):
   export PATH=$HOME/.local/bin:$PATH
   ssh jaita@192.168.2.185 'nohup env PATH="$PATH" python3 -m sparkrun arena benchmark run
   @styles01/lingsante31-airvl-mxfp4-sglang --cluster spark > /tmp/bench-ling31.log 2>&1 &'
   In the SAME minute: confirm first milestone in /tmp/bench-ling31.log (model distributed ->
   container -> grid start). A staging death surfaces <60s; do not call it running without the grid.
3. ARM watcher immediately: setsid nohup bash ~/bench_watch.sh /tmp/bench-ling31.log >/dev/null 2>&1 &
   Then poll ~/lane-logs/watch-*.done + the log with sleeps <=5 min. Grid = 28 cells x3 reps
   (depth 0..100000 x c1/2/5/10, tg 400 exact_tg). Deep cells are LONG (d100000 c10 ~10-15 min/rep);
   prompt-throughput 0 between waves is NORMAL. Judge stalls via bench_watch + /metrics, not log silence.
4. On completion marker: parse the run CSV summary (bench_<id>/runs/*.json) -> c1 decode across depths
   (the acceptance number), prefill rates, any collapsed cells (label them collapsed — normal here).
   Verify the submission: spark-arena.com page renders the REAL HF model id + runtime/TP/nodes;
   the client prints 'uploaded successfully' UNCONDITIONALLY — only the render counts. Send the exact sub id.
5. RELIGHT (the commanded end state = sante still serving):
   bash /home/jaita/launchers/lingsante31-airvl-canonical.sh start --go   (CTX absent = default 262144)
   then health 200 + /v1/models @262144 + one live gen; deciserv :8710 200; keepalive pinging
   model=ling-sante31-airvl; full heatcap.sh HEATCAP-DONE; registry last_verified += bench numbers.
6. Report to owner: submission id + link (only when page renders), c1 decode numbers, aggregates,
   collapsed cells, relight confirmation, any gate notes. Floor-round public claims.

## FALLBACKS / HARD RULES
- If sparkrun fails at sglang runtime LAUNCH (staging death despite validator): capture the error from
  the newest bench_*/runs/*.log, report findings, RELIGHT the lane, and ENH the window report. DO NOT
  hand-run a manual bench (not submission-grade). DO NOT switch engines for the bench (post-run recipe
  edits forbidden; a vLLM variant is a DIFFERENT submission needing its own verified recipe — out of scope tonight).
- Resume only while the cluster is alive; else fresh run. Never edit the recipe post-run.
- No docker/fetch/build side-quests; kill only by explicit PID; NEVER end a turn on a promise — keep
  polling the watcher until DONE/DIED.
- Userland-starve signature (ping ok, sshd banner dead) = box wedge: stop touching, report, wait for
  owner (no BMC). After any mid-CUDA-load kill: no back-to-back CUDA loads (ghost residue law).
- Trash-only. Sudo via ~/.hermes/.env stdin procedure. No asks unless a real blocker needs the owner.

## CONTEXT (why this recipe is what it is)
- Our first (fork) serving attempt garbled: root-caused to (a) our own divergent requant (double-quantized
  MXFP4 experts) + (b) fork-era Marlin MXFP4 MoE missing the SWiGLU clamp (vLLM #65088) + VL rework
  (#65848). The OFFICIAL pack on SGLang flashinfer_mxfp4 route is the verified-correct serving path
  (@sudoingX Dec-02: correct output single Spark 29-34 tok/s; our own sign-off: 36.8-37.0 tok/s @262144).
- Community comparison targets: @sudoingX 29.1-34.2 tok/s official-MXFP4 1x-Spark vLLM; vcruz305 REXL3
  47-48 tok/s EXL3 lane (different engine family, not this submission).
