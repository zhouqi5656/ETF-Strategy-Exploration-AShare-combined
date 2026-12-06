# -*- coding: utf-8 -*-
# calc13: (i) trial-count audit: DSR vs N including failed / replaced submissions; (ii) null-calibrated dispersion V (reviewer M2)
import sys, json, pathlib, importlib.util, os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
# failed_strategies.jsonl: reason != hard_constraints_failed (backtest_failed + diversity_failed), audited 2026-12-05
EXTRA = {'claude': 1, 'chatgpt': 3, 'deepseek': 5}
G = 0.5772156649
NB = 4000; BL = 20


def h(n):
    return (1 - G) * stats.norm.ppf(1 - 1 / n) + G * stats.norm.ppf(1 - 1 / (n * np.e))


def sharpe(X):
    return X.mean(axis=0) / (X.std(axis=0, ddof=1) + 1e-10)


rng = np.random.default_rng(20261401)
OUT = {}
for name, d in T_DIR.items():
    repo = root / d
    os.chdir(repo)
    spec = importlib.util.spec_from_file_location('c13_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['c13_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    w = WIN[name]; wi = w - 1; rw = X[:, wi]
    SR = sharpe(X); sd_all = float(np.std(SR, ddof=1))
    psr = lambda c: float(mod.calc_psr(rw, sr_benchmark=float(c)))
    o = dict(sd_all=sd_all, extra_submissions=EXTRA[name])
    # (i) DSR against N = 60 + extra attempts, and a wider grid; sd_all held fixed
    grid = sorted(set([60, 60 + EXTRA[name], 70, 80, 100]))
    o['dsr_vs_N'] = {str(n): psr(sd_all * h(n)) for n in grid}
    # largest N at which full-set DSR is still < 0.95 is trivial (DSR falls in N); report N needed to pass
    lo, hi = 2.0, 1e6
    target = None
    # find smallest N with DSR>0.95 (if any between 2 and 60): DSR decreasing in N
    if psr(sd_all * h(2)) > 0.95:
        a, b = 2.0, 60.0
        for _ in range(60):
            m = (a + b) / 2
            if psr(sd_all * h(m)) > 0.95: a = m
            else: b = m
        target = a
    o['N_max_for_pass'] = target
    # (ii) null-calibrated dispersion: mean cross-sectional sd of Sharpe under demeaned block bootstrap
    Xd = X - X.mean(axis=0)
    nb = int(np.ceil(T / BL))
    sdn = np.empty(NB)
    for i in range(NB):
        st = rng.integers(0, T, nb)
        idx = ((st[:, None] + np.arange(BL)[None, :]).reshape(-1)[:T]) % T
        sdn[i] = np.std(sharpe(Xd[idx]), ddof=1)
    V0 = float(sdn.mean())
    C = np.corrcoef(X.T); rho = float(C[np.triu_indices(60, 1)].mean())
    keff = rho + (1 - rho) * 60
    o.update(rho_mean=rho, keff=keff, null_sd_mean=V0, null_sd_se=float(sdn.std(ddof=1) / np.sqrt(NB)),
             noise_share_var=float(V0 ** 2 / sd_all ** 2),
             dsr_nullV_N60=psr(V0 * h(60)), dsr_nullV_keff=psr(V0 * h(keff)), dsr_obsV_keff=psr(sd_all * h(keff)),
             dsr_obsV_N60=psr(sd_all * h(60)))
    # sanity: bisection for sr0* and Lemma-1 consistency
    a, b = 0.0, 0.2
    for _ in range(60):
        m = (a + b) / 2
        if psr(m) > 0.95: a = m
        else: b = m
    assert psr(0.0) > 0.95 > psr(0.2), 'bisection bracket invalid'
    o['sr0_star'] = a
    OUT[name] = o
    print('=====', name, flush=True)
    print(json.dumps(o, ensure_ascii=False, default=float), flush=True)
json.dump(OUT, open(WORK / 'calc13_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved calc13_out.json')
