#!/usr/bin/env python3
"""Arena submit guard (spark1).

Wrap `sparkrun benchmark <recipe> --arena --profile @official/spark-arena-v2` and
hard-refuse the upload unless the on-disk run state proves the exact 28-cell
tg128 grid completed and the produced CSV carries it.

Run with the sparkrun uv-tool interpreter:
  ~/.local/share/uv/tools/sparkrun/bin/python arena-submit-guarded.py <slug> [--resume]

Approved slugs live in RECIPES only. The image checked before live fire is the
recipe's own `container:` value read from the registered recipe file.
"""
import csv
import io
import itertools
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

import yaml

PROFILE = '@official/spark-arena-v2'
DEPTH = [0, 4096, 8192, 16384, 32768, 65535, 100000]
CONC = [1, 2, 5, 10]
GRID = sorted(itertools.product(DEPTH, CONC))
ARGS = {'tg': [128], 'pp': [2048], 'depth': DEPTH, 'concurrency': CONC, 'runs': 3, 'prefix_caching': True}
RECIPES_DIR = Path.home() / '.cache/sparkrun/registries/styles01/recipes'
# Ling-fp8 is a two-node TP2 recipe: sparkduo + explicit registered hosts (proven 10/18 pattern).
CLUSTER = {
    'ling-3.0-flash-sante-fp8': ('sparkduo', '10.200.0.1,10.200.0.2'),
    'deepseek-v41-1214-vanilla-tp2': ('sparkduo', '10.200.0.1,10.200.0.2'),
    'deepseek-v41-1017-ablit-tp2': ('sparkduo', '10.200.0.1,10.200.0.2'),
    # solo-gate-v22 test (12/20): spark2-only, registered under sparkduo (NOT 'spark'),
    # same pattern the nanbeige fire proved; spark1 keeps serving Mistral.
    'nemotron-3-nano-30b-a3b-fp8': ('sparkduo', '10.200.0.2'),
    'minicpm5-2b': ('sparkduo', '10.200.0.2'),
}
RECIPES = {
    'lfm3-1.7b-nvfp4',
    'lfm3-vl-2b-nvfp4',
    'medgemma-2-26b-a4b-nvfp4',
    'deepseek-v41-1017-ablit-tp2',
    'minicpm5-2b',
    'nemotron-3-nano-30b-a3b-fp8',
    'ripple-65b-preview-nvfp4-dflash2',
    'ling-3.0-flash-sante-fp8',
    'lingsante31-airvl-mxfp4',
    'deepseek-v41-1214-vanilla-tp2',
    'qwen4-35b-a3b-fp8',
}


def check_results(run_state, csv_text):
    if run_state is None:
        raise ValueError('no on-disk run state found for this benchmark')
    if run_state.profile != PROFILE or run_state.framework != 'llama-benchy':
        raise ValueError('run state does not record the official Arena profile')
    for k in ('tg', 'pp', 'runs', 'prefix_caching'):
        if run_state.base_args.get(k) != ARGS[k]:
            raise ValueError(f'wrong benchmark argument in run state: {k}')
    if run_state.base_args.get('exact_tg'):
        raise ValueError('exact_tg is not allowed')
    if sorted((x['depth'], x['concurrency']) for x in run_state.schedule) != GRID:
        raise ValueError('run state scheduled fewer/different than the 28 distinct Arena pairs')
    if sorted(run_state.completed_indices) != list(range(len(GRID))) or run_state.failed_indices:
        raise ValueError('not all 28 tasks completed successfully')
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    labels = [row.get('test_name', '') for row in rows]
    tg = {int(n) for label in labels for n in re.findall(r'(?<![A-Za-z])tg(\d+)\b', label)}
    if tg != {128}:
        raise ValueError(f'CSV decode targets are {sorted(tg)}, not [128]')
    decode = set()
    for label in labels:
        if not re.match(r'^tg128\b', label):
            continue
        d = re.search(r'@ d(\d+)', label)
        c = re.search(r'\(c(\d+)\)', label)
        if c:
            decode.add((int(d[1]) if d else 0, int(c[1])))
    if decode != set(GRID):
        raise ValueError('CSV lacks tg128 decode rows covering the exact grid')


def main():
    os.environ['HF_HOME'] = str(Path.home() / '.cache/huggingface')
    import sparkrun
    from sparkrun.api._errors import BenchmarkFailed
    from sparkrun.plugins.sparkarena import integration
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.application import main as cli

    if sparkrun.__version__ != '0.4.4':  # revalidated 2026-12-21 vs 0.4.4 on-box: imports, integration.complete hook, gate attach, 28-task schedule all verified via --dry-run (receipt log /tmp/dsv41-arena-053746.log predecessor)
        sys.exit('REFUSE: revalidate guard against installed Sparkrun before upgrading')
    raw = list(sys.argv[1:])
    resume = '--resume' in raw
    dry = '--dry-run' in raw
    opts = [o for o in raw if o not in ('--resume', '--dry-run')]
    if len(opts) != 1 or opts[0] not in RECIPES:
        sys.exit('Usage: arena-submit-guarded.py <slug> [--resume]')
    slug = opts[0]
    recipe = yaml.safe_load((RECIPES_DIR / (slug + '.yaml')).read_text())
    image = str(recipe['container'])
    cluster, hosts = CLUSTER.get(slug, ('spark', None))
    if not resume and not dry:
        # Drain gate is TARGET-aware (patched 2026-12-19, nanbeige launch): probe :8000 on
        # the hosts this run occupies, not blanket-localhost. Spark1's own address maps to
        # the local socket; spark2 (10.200.0.2) is probed over the RoCE link. Unchanged for
        # solo/sparkduo slugs: cluster spark -> hosts None -> localhost; TP2 recipes list
        # 10.200.0.1 (probed locally) + 10.200.0.2.
        own = {'192.168.2.185', '10.200.0.1'}
        addrs = ['127.0.0.1'] if not hosts else [h.strip() for h in str(hosts).split(',') if h.strip()]
        targets = ['127.0.0.1' if h in own else h for h in addrs]
        for tgt in sorted(set(targets)):
            with socket.socket() as sock:
                sock.settimeout(2)
                if sock.connect_ex((tgt, 8000)) == 0:
                    sys.exit('REFUSE: port 8000 occupied on %s; use an approved drained window' % tgt)
        if subprocess.run(['docker', 'image', 'inspect', image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8).returncode:
            sys.exit('REFUSE: recipe image %s not staged locally (pull it inside the window first)' % image)
    original = integration.complete

    def complete(context):
        if context.dry_run:
            context.emitter.info('ESTATE UPLOAD GATE ATTACHED (dry-run)')
        else:
            try:
                from sparkrun.benchmarking.run_state import BenchmarkRunState
                bid = None
                if context.state is not None and getattr(context.state, 'benchmark_id', None):
                    bid = context.state.benchmark_id
                elif context.result is not None:
                    bid = getattr(context.result, 'benchmark_id', None)
                if not bid:
                    raise ValueError('no benchmark id available to locate run state')
                run_state = BenchmarkRunState.load(bid, str(SparkrunConfig().cache_dir))
                csv_text = (context.result.results or {}).get('csv', '') if context.result else ''
                check_results(run_state, csv_text)
                context.emitter.info('ESTATE UPLOAD GATE PASSED: exact tg128 grid, all 28 tasks complete')
            except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
                raise BenchmarkFailed(f'REFUSE upload: {exc}', exit_code=1) from exc
        # ---------- DISPLAY-CARRY (post-clobber wrapper, 12/21) ----------
        # The plugin's checkpoint() runs INSIDE original(context) and re-clobbers
        # effective_recipe_text + metadata_json from the runner's provenance (the
        # nanbeige lesson: pre-clobber enrichment was dead code for fresh fires).
        # Wrap checkpoint: enrich AFTER the clobber. Display-only; run-truth untouched.
        orig_ckpt = integration.checkpoint

        def ckpt(ctx):
            try:
                orig_ckpt(ctx)
                cur = yaml.safe_load((RECIPES_DIR / (slug + '.yaml')).read_text()) or {}
                staged = ctx.data.get('effective_recipe_text')
                if staged and not ctx.data.get('display_enriched'):
                    d_eff = yaml.safe_load(staged) or {}
                    cur_desc = str(cur.get('description', '') or '').strip()
                    d_id = str((cur.get('metadata') or {}).get('display_model_id', '') or '').strip()
                    touched = False
                    if not str(d_eff.get('description', '') or '').strip() and cur_desc:
                        d_eff['description'] = cur_desc
                        touched = True
                    md2 = dict(d_eff.get('metadata') or {})
                    if cur_desc and not str(md2.get('description', '') or '').strip():
                        md2['description'] = cur_desc
                        d_eff['metadata'] = md2
                        touched = True
                    if d_id and str(d_eff.get('model', '') or '').startswith('/'):
                        d_eff['model'] = d_id
                        touched = True
                    ctx.data['effective_recipe_text'] = yaml.safe_dump(d_eff, sort_keys=False)
                    # provenance: recipe.model / hf_model for the metadata.json payload
                    mj = dict(ctx.data.get('metadata_json') or {})
                    rec = dict(mj.get('recipe') or {})
                    hf_model = str(rec.get('hf_model', '') or '').strip()
                    shown = str(rec.get('model', '') or '').strip()
                    if d_id and (shown.startswith('/') or not hf_model):
                        rec['model'] = rec['hf_model'] = d_id
                        rec['served_model_name'] = str((d_eff.get('defaults') or {}).get('served_model_name', '')) or rec.get('served_model_name', '')
                        mj['recipe'] = rec
                        ctx.data['metadata_json'] = mj
                    if touched or d_id:
                        ctx.data['display_enriched'] = True
                        ctx.emitter.info('DISPLAY-CARRY: post-clobber enrichment applied (description + model token)')
            except Exception as exc:  # display-only; never block the upload for it
                ctx.emitter.info(f'DISPLAY-CARRY skipped ({exc})')
        integration.checkpoint = ckpt
        try:
            return original(context)
        finally:
            integration.checkpoint = orig_ckpt

    integration.complete = complete
    argv = ['-v', 'benchmark', '@styles01/' + slug, '--arena', '--profile', PROFILE, '--cluster', cluster]
    argv += ['--hosts', hosts] if hosts else []
    argv += ['--resume'] if resume else []
    argv += ['--dry-run'] if dry else []
    sys.argv[1:] = argv
    cli()


if __name__ == '__main__':
    main()
