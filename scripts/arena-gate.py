#!/usr/bin/env python3
"""arena-gate — bulletproof pre-submit validator for Spark Arena submissions.

WHY THIS EXISTS
    17 of our submissions were unranked because the local spark-arena-v2 profile
    had been patched to tg 400 + exact_tg. The arena replied:
      "you're upload tg 400 instead of the standard tg 128.
       You have not followed the tab 'How to benchmark'"
    This gate refuses to let a submission be uploaded unless it matches the
    PUBLISHED spec exactly. It does not trust our local profile — it checks the
    actual benchmark.csv the run produced.

SOURCES OF TRUTH (verified 2026-12-08 against spark-arena.com "How to benchmark"
tab and github.com/spark-arena/recipe-registry/benchmarking/spark-arena-v2.yaml)
    frame work : llama-benchy
    depth      : 0 4096 8192 16384 32768 65535 100000
    pp         : 2048
    tg         : 128            <-- the one we got wrong
    concurrency: 1 2 5 10
    prefix     : caching on
    runs       : 3              <-- NOTE: the tab's copy-paste command OMITS --runs.
                                    The profile says runs: 3. A pasted command does
                                    1 run per cell and is NOT a full submission.

WHAT "104 CELLS" ACTUALLY MEANS
    4 test kinds x depths x concurrencies. At depth 0 only pp/tg apply, so the
    full grid is 104 rows. A grid short of that was killed partway through, e.g.
        56 rows = stopped after d16384      (no 32768/65535/100000)
        40 rows = stopped after d8192
    A partial grid is NOT a valid submission.

USAGE
    arena-gate.py --csv path/to/benchmark.csv
    arena-gate.py --csv ... --profile ~/.cache/sparkrun/registries/*/benchmarking/spark-arena-v2.yaml
Exit 0 = safe to upload. Exit 1 = REFUSE, with the reason.
"""
import argparse
import csv
import re
import sys

REQUIRED_DEPTHS = {0, 4096, 8192, 16384, 32768, 65535, 100000}
REQUIRED_CONCURRENCY = {1, 2, 5, 10}
REQUIRED_TG = 128
REQUIRED_PP = 2048
FULL_GRID_ROWS = 104          # 4 kinds x 7 depths x 4 concs, minus depth-0 dupes
MIN_FULL_GRID = 100           # tolerate a couple of dropped cells, not a truncated run


def fail(msg):
    print("REFUSE: %s" % msg)
    return 1


def parse_cell(name):
    """'pp2048 @ d8192 (c5)' -> ('pp2048', 8192, 5). 'tg400 (c1)' -> ('tg400', 0, 1)."""
    kind = name.split(" @ ")[0].strip()
    kind = re.sub(r"\s*\(c\d+\)$", "", kind).strip()
    depth = 0
    m = re.search(r"@ d(\d+)", name)
    if m:
        depth = int(m.group(1))
    conc = 0
    m = re.search(r"\(c(\d+)\)", name)
    if m:
        conc = int(m.group(1))
    return kind, depth, conc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--profile", help="optional spark-arena-v2.yaml to cross-check")
    a = ap.parse_args()

    # ---- 1. profile check (the thing that caused the outage) ----
    if a.profile:
        try:
            import yaml
            p = yaml.safe_load(open(a.profile))
            args = (p or {}).get("args") or {}
            tg = args.get("tg")
            if tg != [REQUIRED_TG]:
                return fail("local profile tg is %r, required [%d]. "
                            "FIX THE PROFILE before running anything." % (tg, REQUIRED_TG))
            if args.get("exact_tg"):
                return fail("local profile sets exact_tg. The arena does not accept it.")
            if args.get("pp") != [REQUIRED_PP]:
                return fail("local profile pp is %r, required [%d]." % (args.get("pp"), REQUIRED_PP))
            if set(args.get("depth") or []) != REQUIRED_DEPTHS:
                return fail("local profile depth %r != required %r."
                            % (args.get("depth"), sorted(REQUIRED_DEPTHS)))
            if set(args.get("concurrency") or []) != REQUIRED_CONCURRENCY:
                return fail("local profile concurrency %r != required %r."
                            % (args.get("concurrency"), sorted(REQUIRED_CONCURRENCY)))
            if args.get("runs") != 3:
                return fail("local profile runs is %r, required 3." % (args.get("runs"),))
            print("profile OK: tg=128 pp=2048 depth=7 concurrency=4 runs=3")
        except FileNotFoundError:
            return fail("profile not found: %s" % a.profile)

    # ---- 2. the actual results ----
    rows = list(csv.DictReader(open(a.csv)))
    if not rows:
        return fail("csv has no data rows")

    kinds = {}
    depths, concs = set(), set()
    for r in rows:
        k, d, c = parse_cell(r.get("test_name", ""))
        kinds[k] = kinds.get(k, 0) + 1
        depths.add(d)
        concs.add(c)

    # tg must be exactly 128 and NOT 400
    if any("tg400" in k for k in kinds):
        return fail("results contain tg400 cells. The arena scores tg 128 ONLY. "
                    "This is the exact bug that unranked 17 submissions.")
    if not any(k.endswith(str(REQUIRED_TG)) or k == "tg%d" % REQUIRED_TG for k in kinds):
        return fail("results contain no tg%d cells (kinds seen: %s)"
                    % (REQUIRED_TG, sorted(kinds)))
    if any(re.fullmatch(r"tg\d+", k) and k != "tg%d" % REQUIRED_TG for k in kinds):
        bad = [k for k in kinds if re.fullmatch(r"tg\d+", k) and k != "tg%d" % REQUIRED_TG]
        return fail("results use %s, required tg%d" % (bad, REQUIRED_TG))

    if "pp2048" not in kinds and not any(k.startswith("pp2048") for k in kinds):
        return fail("results have no pp2048 cells (kinds: %s)" % sorted(kinds))

    missing_d = REQUIRED_DEPTHS - depths
    if missing_d:
        return fail("missing depths %s — the run was truncated. "
                    "A partial grid is not a submission." % sorted(missing_d))
    missing_c = REQUIRED_CONCURRENCY - concs
    if missing_c:
        return fail("missing concurrency %s — run truncated." % sorted(missing_c))

    if len(rows) < MIN_FULL_GRID:
        return fail("only %d rows; full grid is %d. Run truncated at a depth boundary."
                    % (len(rows), FULL_GRID_ROWS))

    print("results OK: %d rows, kinds=%s, depths=7, concurrency=%s"
          % (len(rows), sorted(kinds), sorted(concs)))
    print("SAFE TO SUBMIT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
