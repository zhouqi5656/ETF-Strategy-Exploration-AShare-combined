# -*- coding: utf-8 -*-
# calc20: fixed-qualified-set bootstrap p on the SAME draws/null/block length as calc18 (zero-skill null, 20-day stationary blocks, 20,000 draws)
#  p_fixed_max_sr : largest Sharpe within the qualified set reaches the winner's (n=1 -> the single candidate)
#  p_topn_cagr    : top-n by CAGR (n = size of qualified set), largest Sharpe within them reaches winner's  (re-computed here on the same draws)
#  p_top1_cagr, p_all_max : highest-CAGR candidate of all 60; max Sharpe of all 60
import sys, json, pathlib, os, time
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
t0 = time.time()


def sharpe(X):
    return X.mean(axis=0) / (X.std(axis=0, ddof=1) + 1e-10)


def stationary_idx(rng, T, mean_block):
    p = 1.0 / mean_block
    new = rng.random(T) < p; new[0] = True
    starts = rng.integers(0, T, T)
    pos = np.arange(T)
    last = np.maximum.accumulate(np.where(new, pos, 0))
    return (starts[last] + (pos - last)) % T


OUT = {}
for name, d in T_DIR.items():
    repo = root / d
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    rows = [json.loads(l) for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8') if l.strip()]
    qual = sorted(int(str(r['round_id']).lstrip('Rr_')) for r in rows if r.get('hard_constraints_passed'))
    qi = [k - 1 for k in qual]; nq = len(qi)
    SR = sharpe(X); sw = SR[WIN[name] - 1]
    Xd = X - X.mean(axis=0)
    rng = np.random.default_rng(20261501)
    c_fix = c_topn = c_top1 = c_max = 0
    for i in range(NB):
        idx = stationary_idx(rng, T, 20)
        Zb = Xd[idx]
        cg = np.log1p(Zb).sum(axis=0)
        s = sharpe(Zb)
        order = np.argsort(-cg)
        c_fix += s[qi].max() >= sw
        c_topn += s[order[:nq]].max() >= sw
        c_top1 += s[order[0]] >= sw
        c_max += s.max() >= sw
    o = dict(n_qual=nq, p_fixed_max_sr=c_fix / NB, p_topn_cagr=c_topn / NB, p_top1_cagr=c_top1 / NB, p_all_max_sr=c_max / NB)
    o['ratio_topn_over_fixed'] = o['p_topn_cagr'] / o['p_fixed_max_sr']
    o['ratio_top1_over_fixed'] = o['p_top1_cagr'] / o['p_fixed_max_sr']
    OUT[name] = o
    print(name, json.dumps(o), round(time.time() - t0), 's', flush=True)
OUT['meta'] = dict(NB=NB)
json.dump(OUT, open(WORK / 'calc20_out.json', 'w', encoding='utf-8'), indent=1)
print('saved calc20_out.json')
