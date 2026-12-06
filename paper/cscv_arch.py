# -*- coding: utf-8 -*-
"""Recompute CSCV PBO (60 candidates, 10 blocks) on the archived return matrices.
Run from anywhere: python paper/cscv_arch.py
Output: paper/outputs/cscv_arch_out.json
"""
import sys, json, pathlib, importlib.util, os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / 'paper' / 'outputs' / 'cscv_arch_out.json'
OUT = {}
for name in ('claude', 'chatgpt', 'deepseek'):
    repo = ROOT / name
    cdir = repo / 'outputs' / 'cscv_pbo_60'
    os.chdir(repo); sys.path.insert(0, str(repo)); sys.modules.pop('prepare', None)
    spec = importlib.util.spec_from_file_location('cs_' + name, repo / 'standard_cscv_pbo_60.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['cs_' + name] = mod; spec.loader.exec_module(mod)
    arch_f = cdir / 'common_daily_net_returns.csv'
    arch = pd.read_csv(arch_f, index_col=0, parse_dates=True)
    r = mod.compute_cscv(arch, 10)
    result = dict(pbo=float(r['pbo']), median_logit=float(r['median_logit']),
                  n_splits=int(r.get('n_splits', r.get('n_combinations', -1))))
    print(name, 'PBO %.6f  median logit %.4f' % (result['pbo'], result['median_logit']))
    OUT[name] = {'arch': result}
    sys.path.remove(str(repo))
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
json.dump(OUT, open(OUT_PATH, 'w', encoding='utf-8'), indent=1)
print('saved', OUT_PATH.relative_to(ROOT))
