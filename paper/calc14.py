# -*- coding: utf-8 -*-
# calc14: (i) CSV-compounded CAGR vs repo runs.jsonl ann_return cross-check; (ii) real-log CAGR-floor scan;
# (iii) operational noise-floor L0 = sqrt((1-rho_bar)/T) for Proposition 1 and its ratio to thr = sr0*/h(60)
import sys, json, pathlib, importlib.util, os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
G = 0.5772156649


def h(n):
    return (1 - G) * stats.norm.ppf(1 - 1 / n) + G * stats.norm.ppf(1 - 1 / (n * np.e))


OUT = {}
for name, d in T_DIR.items():
    repo = root / d
    os.chdir(repo)
    spec = importlib.util.spec_from_file_location('c14_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['c14_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    wi = WIN[name] - 1; rw = X[:, wi]
    psr = lambda c: float(mod.calc_psr(rw, sr_benchmark=float(c)))
    SR = X.mean(axis=0) / (X.std(axis=0, ddof=1) + 1e-10)
    sd_all = float(SR.std(ddof=1))
    cagr = np.cumprod(1 + X, axis=0)[-1] ** (252.0 / T) - 1
    rows = {}
    hc = {}
    for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8'):
        if l.strip():
            r = json.loads(l); rows[int(str(r['round_id']).lstrip('Rr_'))] = r
    rep = np.array([rows[k]['metrics']['ann_return'] for k in range(1, 61)])
    qual = sorted(k for k, r in rows.items() if r.get('hard_constraints_passed'))
    o = dict(T=T, cagr_vs_repo_max_abs_diff=float(np.abs(cagr - rep).max()), cagr_vs_repo_median_abs_diff=float(np.median(np.abs(cagr - rep))),
             winner_cagr_csv=float(cagr[wi]), winner_cagr_repo=float(rep[wi]), qual=qual,
             qual_equals_floor12_csv=bool(sorted((np.where(cagr > 0.12)[0] + 1).tolist()) == qual),
             qual_equals_floor12_repo=bool(sorted((np.where(rep > 0.12)[0] + 1).tolist()) == qual))
    # sr0*, thr
    a, b = 0.0, 0.2
    for _ in range(60):
        m = (a + b) / 2
        if psr(m) > 0.95: a = m
        else: b = m
    assert psr(0.0) > 0.95 > psr(0.2)
    star = a; thr = star / h(60)
    C = np.corrcoef(X.T); rho = float(C[np.triu_indices(60, 1)].mean())
    L0 = float(np.sqrt((1 - rho) / T))
    o.update(sr0_star=star, thr=thr, rho_bar=rho, L0=L0, L0_over_thr=float(L0 / thr), dsr_at_L0=psr(L0 * h(60)), dsr_full=psr(sd_all * h(60)),
             rho_max_assumed_for_L0_ge_thr=float(1 - thr ** 2 * T))
    # floor scan on the repo-defined CAGR (ann_return) and on csv CAGR; winner must be inside S
    scan = {}
    for f in (0.0, 0.03, 0.06, 0.08, 0.10, 0.12, 0.14):
        S = np.where(rep > f)[0]
        if wi not in S:
            scan['%.2f' % f] = dict(n=int(len(S)), winner_in=False); continue
        n = len(S)
        if n >= 2:
            sdS = float(SR[S].std(ddof=1)); dS = psr(sdS * h(n))
        else:
            sdS = None; dS = psr(0.0)
        scan['%.2f' % f] = dict(n=int(n), winner_in=True, sd_S=sdS, ratio=None if sdS is None else sdS / sd_all, dsr_S=dS,
                               dsr_S_count_only=psr(sd_all * h(n)) if n >= 2 else None)
    o['floor_scan_repo_cagr'] = scan
    OUT[name] = o
    print('=====', name, flush=True)
    print(json.dumps({k: v for k, v in o.items() if k != 'floor_scan_repo_cagr'}, ensure_ascii=False, default=float), flush=True)
    for f, v in scan.items(): print('  floor', f, json.dumps(v, default=float), flush=True)
json.dump(OUT, open(WORK / 'calc14_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved calc14_out.json')
