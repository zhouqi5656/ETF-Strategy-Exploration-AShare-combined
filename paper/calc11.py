# -*- coding: utf-8 -*-
import sys, json, pathlib, importlib.util, os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import brentq
root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
G = 0.5772156649
def h(n):
    return (1 - G) * stats.norm.ppf(1 - 1 / n) + G * stats.norm.ppf(1 - 1 / (n * np.e))
def sharpe(X):
    return X.mean(axis=0) / (X.std(axis=0, ddof=1) + 1e-10)
def stationary_idx(rng, T, mean_block):
    p = 1.0 / mean_block
    new = rng.random(T) < p; new[0] = True
    starts = rng.integers(0, T, T)
    pos = np.arange(T)
    last = np.maximum.accumulate(np.where(new, pos, 0))
    return (starts[last] + (pos - last)) % T
def spa_stepm(X, B, rng, mean_block):
    T, K = X.shape
    dbar = X.mean(axis=0)
    boot = np.empty((B, K))
    for b in range(B):
        boot[b] = X[stationary_idx(rng, T, mean_block)].mean(axis=0)
    om = boot.std(axis=0, ddof=1) * np.sqrt(T) + 1e-12
    t_obs = np.sqrt(T) * dbar / om
    stat = max(t_obs.max(), 0.0)
    thr = -np.sqrt(2 * np.log(np.log(T)))
    mu_c = np.where(t_obs <= thr, dbar, 0.0)
    Z = np.sqrt(T) * (boot - dbar + mu_c) / om
    p_spa = float((np.maximum(Z.max(axis=1), 0.0) >= stat).mean())
    Zrc = np.sqrt(T) * (boot - dbar) / om
    p_rc = float((np.maximum(Zrc.max(axis=1), 0.0) >= stat).mean())
    alive = list(range(K)); rejected = []
    while alive:
        crit = np.quantile(Zrc[:, alive].max(axis=1), 0.95)
        new = [j for j in alive if t_obs[j] > crit]
        if not new: break
        rejected += new; alive = [j for j in alive if j not in new]
    return p_spa, p_rc, rejected

try:
    from arch.bootstrap import optimal_block_length
    HAVE_ARCH = True
except Exception as e:
    HAVE_ARCH = False
print('arch available:', HAVE_ARCH, flush=True)

RES = {}
for name, d in T_DIR.items():
    repo = root / d; os.chdir(repo)
    spec = importlib.util.spec_from_file_location('prep_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['prep_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    w = WIN[name]; rw = X[:, w - 1]; SR = sharpe(X); sd_all = float(np.std(SR, ddof=1))
    def psr(x): return float(mod.calc_psr(rw, sr_benchmark=x))
    lo, hi = 0.0, 0.2
    for _ in range(60):
        mid = (lo + hi) / 2
        if psr(mid) > 0.95: lo = mid
        else: hi = mid
    star = lo
    out = dict(sr0_star=star, sd_all=sd_all)
    print('=====', name, flush=True)
    target = star / sd_all
    try:
        nstar = brentq(lambda n: h(n) - target, 1.0001, 1e6)
    except Exception:
        nstar = None
    out['N_star'] = nstar
    grid = [2, 3, 4, 5, 8, 12, 20, 30, 60, 120, 300, 600]
    out['dsr_vs_N'] = {str(n): psr(sd_all * h(n)) for n in grid}
    print(' N* =', nstar, ' dsr_vs_N', {k: round(v, 3) for k, v in out['dsr_vs_N'].items()}, flush=True)
    if HAVE_ARCH:
        pw = optimal_block_length(pd.DataFrame(X))
        stat_bl = pw['stationary'].to_numpy()
        out['pw'] = dict(median=float(np.median(stat_bl)), mean=float(stat_bl.mean()), p90=float(np.quantile(stat_bl, 0.9)), winner=float(stat_bl[w - 1]), max=float(stat_bl.max()))
        print(' PW stationary block length', out['pw'], flush=True)
        pw_bl = max(2.0, float(np.median(stat_bl)))
    else:
        pw_bl = 20.0
    rng = np.random.default_rng(20261209)
    sens = {}
    for bl in sorted(set([1, 5, 10, round(pw_bl, 1), 20, 40, 60])):
        p_spa, p_rc, rej = spa_stepm(X, 2000, rng, bl)
        sens[str(bl)] = dict(p_spa=p_spa, p_rc=p_rc, n_rej=len(rej), winner_rej=bool((w - 1) in rej))
        print('  block', bl, sens[str(bl)], flush=True)
    out['block_sens'] = sens; out['pw_block_used'] = pw_bl
    p = np.array([max(1.0 - float(mod.calc_psr(X[:, k], sr_benchmark=0.0)), 1e-16) for k in range(60)])
    order = np.argsort(p); ps = p[order]; m = 60
    holm = np.minimum(np.maximum.accumulate((m - np.arange(m)) * ps), 1.0)
    c = (1.0 / np.arange(1, m + 1)).sum()
    bhy = np.minimum(np.minimum.accumulate((ps * m * c / np.arange(1, m + 1))[::-1])[::-1], 1.0)
    bonf = np.minimum(ps * m, 1.0)
    rk = int(np.where(order == (w - 1))[0][0])
    def haircut(adj):
        z_obs = stats.norm.isf(min(p[w - 1], 0.5)); z_adj = stats.norm.isf(min(adj, 0.999999))
        return float(1.0 - z_adj / z_obs) if z_obs > 0 else None
    out['holm'] = dict(n_reject_holm=int((holm < 0.05).sum()), n_reject_bonf=int((bonf < 0.05).sum()), n_reject_bhy=int((bhy < 0.05).sum()),
        winner_rank=rk + 1, winner_p=float(p[w - 1]), winner_holm=float(holm[rk]), winner_bonf=float(bonf[rk]), winner_bhy=float(bhy[rk]),
        haircut_holm=haircut(float(holm[rk])), haircut_bhy=haircut(float(bhy[rk])), haircut_bonf=haircut(float(bonf[rk])),
        winner_sr_ann=float(SR[w - 1] * np.sqrt(252)))
    print(' holm/hlz', out['holm'], flush=True)
    RES[name] = out
json.dump(RES, open(WORK / 'calc11_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved calc11_out.json')
