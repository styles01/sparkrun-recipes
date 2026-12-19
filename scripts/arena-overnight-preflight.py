#!/usr/bin/env python3
"""Spark1 read-only rehearsal: ssh -T larryspark '~/.local/share/uv/tools/sparkrun/bin/python -' < this file.

No GPU load, teardown, or upload. The real dry-run skips authentication; live execution checks it.
"""
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

HOME = Path.home()
os.environ['HF_HOME'] = str(HOME / '.cache/huggingface')
os.environ['PATH'] = str(HOME / '.local/bin') + os.pathsep + os.environ['PATH']
from sparkrun.core.config import SparkrunConfig

PROFILE = '@official/spark-arena-v2'
DEPTHS = [0, 4096, 8192, 16384, 32768, 65535, 100000]
CONC = [1, 2, 5, 10]
TARGETS = (
    ('lfm3-1.7b-nvfp4', 'LiquidAI/LFM3-1.7B-NVFP4', [1829744600]),
    ('lfm3-vl-2b-nvfp4', 'LiquidAI/LFM3-VL-2B-NVFP4', [2208530312]),
    ('medgemma-2-26b-a4b-nvfp4', 'biltiqai/medgemma-2-26B-A4B-it-NVFP4', [8786620520, 10001865404]),
)


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def main():
    c = SparkrunConfig()
    need(c.hf_cache_dir == Path(os.environ['HF_HOME']), 'wrong effective HF cache')
    registry = c.cache_dir / 'registries'
    profile_file = registry / '_url_70b481ce5ca0/benchmarking/spark-arena-v2.yaml'
    profile = yaml.safe_load(profile_file.read_text())
    expected = list(itertools.product(DEPTHS, CONC))
    need(profile['framework'] == 'llama-benchy', 'wrong framework')
    need(profile['args'] == dict(depth=DEPTHS, concurrency=CONC, pp=[2048], tg=[128], prefix_caching=True, runs=3), 'official profile arguments changed')
    for slug, model, sizes in TARGETS:
        recipe = yaml.safe_load((registry / 'styles01/recipes' / (slug + '.yaml')).read_text())
        need(recipe['model'] == model and recipe['runtime'] == 'vllm-distributed', f'{slug}: recipe identity mismatch')
        need(recipe['defaults']['served_model_name'] == model and int(recipe['defaults']['port']) == 8000, f'{slug}: endpoint mismatch')
        hub = c.hf_cache_dir / 'hub' / ('models--' + model.replace('/', '--'))
        rev = (hub / 'refs/main').read_text().strip()
        need(re.fullmatch('[a-f0-9]{40}', rev), f'{slug}: invalid revision')
        snapshot = hub / 'snapshots' / rev
        json.loads((snapshot / 'config.json').read_text())
        actual = sorted(f.stat().st_size for f in snapshot.glob('*.safetensors'))
        need(actual == sizes, f'{slug}: unexpected shard bytes {actual}')
        image = recipe['container']
        guard = HOME / 'sparkrun-recipes/scripts/arena-submit-guarded.py'
        argv = [sys.executable, str(guard), slug]
        run = subprocess.run(argv + ['--dry-run'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=45)
        out = run.stdout
        if run.returncode or re.search(r'(?im)^\s*error[: ]', out):
            print('\n'.join(l for l in out.splitlines() if re.match(r'(?i)^\s*error[: ]', l)))
            raise RuntimeError(f'{slug}: Arena dry-run rejected (rc={run.returncode})')
        need(re.findall(r'(?m)^(?:Benchmark )?Profile:\s*(\S+)\s*$', out) == [PROFILE], f'{slug}: wrong resolved profile')
        cells = [(int(d), int(n)) for d,n in re.findall(r'task \d+: d=(\d+) c=(\d+)',out)]
        need(sorted(cells) == expected, f'{slug}: missing, extra, or duplicate Arena tasks')
        serve = out.partition('Serve command:')[2].partition('Step 2/3: Running benchmark')[0]
        for flag, value in (('--max-model-len', '262144'), ('--max-num-seqs', '10'), ('--port', '8000'), ('--served-model-name', model)):
            need(re.findall(r'(?<!\S)' + flag + r'\s+(\S+)', serve) == [value], f'{slug}: wrong emitted {flag}')
        for arg, value in (('tg', '[128]'), ('pp', '[2048]'), ('runs', '3'), ('prefix_caching', 'True')):
            need(re.findall(r'(?m)^\s*' + arg + r':\s*(\S+)\s*$', out) == [value], f'{slug}: wrong effective benchmark {arg}')
        need(not re.search(r'(?m)^\s*exact_tg:\s*True', out), f'{slug}: exact_tg override present')
        need('Would upload results to Spark Arena' in out and 'ESTATE UPLOAD GATE ATTACHED' in out, f'{slug}: guarded upload path not attached')
        print(f'PASS {model} {rev} {sum(actual)} bytes {image} | 28 tasks, guarded upload path', flush=True)
    print('PREFLIGHT PASS (dry-run only; no live submission)')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f'REFUSE: {exc}')