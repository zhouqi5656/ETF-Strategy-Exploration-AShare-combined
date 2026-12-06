# -*- coding: utf-8 -*-
# calc19: block-length sensitivity of the selection bootstrap (zero-skill null, demeaned), rule = highest CAGR of all 60 (the rule that produced the winners)
# also: max-Sharpe statistic. 10,000 draws per block length.
import sys, json, pathlib, importlib.util, os, time
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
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
    SR = sharpe(X); sw = SR[WIN[name] - 1]
    Xd = X - X.mean(axis=0)
    rng = np.random.default_rng(20261401)
    o = {}
    for blk in (5, 20, 60):
        a = b = 0
        for i in range(NB):
            idx = stationary_idx(rng, T, blk)
            Zb = Xd[idx]
            cg = np.log1p(Zb).sum(axis=0)
            s = sharpe(Zb)
            a += s[np.argmax(cg)] >= sw
            b += s.max() >= sw
        o['block%d' % blk] = dict(p_top1_cagr=a / NB, p_max_sharpe=b / NB)
    OUT[name] = o
    print(name, json.dumps(o), round(time.time() - t0), 's', flush=True)
OUT['meta'] = dict(NB=NB)
json.dump(OUT, open(WORK / 'calc19_out.json', 'w', encoding='utf-8'), indent=1)
print('saved calc19_out.json')
