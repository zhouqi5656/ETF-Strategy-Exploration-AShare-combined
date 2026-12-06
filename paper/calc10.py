# -*- coding: utf-8 -*-
import sys, json, pathlib, importlib.util, os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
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

def spa_stepm(X, cols, B, rng, mean_block=20):
    """Hansen (2005) SPA (consistent p) and Romano-Wolf StepM against a zero benchmark, on columns `cols`."""
    Xs = X[:, cols]; T, K = Xs.shape
    dbar = Xs.mean(axis=0)
    boot = np.empty((B, K))
    for b in range(B):
        boot[b] = Xs[stationary_idx(rng, T, mean_block)].mean(axis=0)
    om = boot.std(axis=0, ddof=1) * np.sqrt(T) + 1e-12   # long-run sd of sqrt(T)*mean
    t_obs = np.sqrt(T) * dbar / om
    stat = max(t_obs.max(), 0.0)
    thr = -np.sqrt(2 * np.log(np.log(T)))
    mu_c = np.where(t_obs <= thr, dbar, 0.0) * 0 + np.where(t_obs <= thr, dbar, 0.0)
    # Hansen: mu_c = dbar * 1{t <= -sqrt(2 loglog T)}; otherwise 0
    Z = np.sqrt(T) * (boot - dbar + mu_c) / om
    stat_b = np.maximum(Z.max(axis=1), 0.0)
    p_spa = float((stat_b >= stat).mean())
    # White RC (no recentering for poor alternatives)
    Zrc = np.sqrt(T) * (boot - dbar) / om
    p_rc = float((np.maximum(Zrc.max(axis=1), 0.0) >= stat).mean())
    # StepM (Romano-Wolf), alpha=5%
    alive = list(range(K)); rejected = []
    while alive:
        crit = np.quantile(Zrc[:, alive].max(axis=1), 0.95)
        new = [j for j in alive if t_obs[j] > crit]
        if not new: break
        rejected += new; alive = [j for j in alive if j not in new]
    return dict(K=K, t_max=float(t_obs.max()), p_spa=p_spa, p_rc=p_rc, n_rejected_stepm=len(rejected),
                rejected_cols=[int(cols[j]) for j in rejected])

RES = {}
for name, d in T_DIR.items():
    repo = root / d; os.chdir(repo)
    spec = importlib.util.spec_from_file_location('prep_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['prep_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    rows = [json.loads(l) for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8') if l.strip()]
    cagr = {r['round_id']: r['metrics']['ann_return'] for r in rows}
    qual = sorted(r['round_id'] for r in rows if r.get('hard_constraints_passed'))
    SR = sharpe(X); w = WIN[name]; rw = X[:, w - 1]
    sd_all = float(np.std(SR, ddof=1))
    def psr(x): return float(mod.calc_psr(rw, sr_benchmark=x))
    lo, hi = 0.0, 0.2
    for _ in range(60):
        mid = (lo + hi) / 2
        if psr(mid) > 0.95: lo = mid
        else: hi = mid
    star = lo
    diag = mod.calc_psr_diagnostics(rw)
    sig_hat = (SR[w - 1] - star) / stats.norm.ppf(0.95)
    out = dict(winner=w, sr0_star=star, sigma_hat=float(sig_hat), hac_lag=diag['hac_lag'], hac_vr=diag['hac_variance_ratio'])
    rng = np.random.default_rng(20261206)
    print('=====', name, flush=True)

    # A. floor sweep
    sweep = []
    allk = list(range(1, 61)); others = [k for k in allk if k != w]
    for f100 in range(0, 26):
        f = f100 / 100.0
        ks = [k for k in allk if cagr[k] > f]
        if w not in ks: sweep.append(dict(floor=f, n=len(ks), winner_in=False)); continue
        n = len(ks); sd = float(np.std(SR[[k - 1 for k in ks]], ddof=1)) if n > 1 else None
        s0 = sd * h(n) if n > 1 else 0.0
        cnt_pass = None
        if n >= 2 and n < 60:
            hit = 0
            for _ in range(2000):
                sub = [w] + list(rng.choice(others, n - 1, replace=False))
                s = float(np.std(SR[[k - 1 for k in sub]], ddof=1)) * h(n); hit += s < star
            cnt_pass = hit / 2000
        sweep.append(dict(floor=f, n=n, winner_in=True, sd_ratio=(sd / sd_all if sd else None), sr0=s0, dsr=psr(s0), count_only_pass=cnt_pass))
    out['sweep'] = sweep
    # smallest floor at which winner passes and largest floor that still includes winner
    ok = [s for s in sweep if s.get('winner_in') and s['dsr'] > 0.95]
    out['min_floor_pass'] = ok[0]['floor'] if ok else None
    out['max_floor_incl'] = max(s['floor'] for s in sweep if s.get('winner_in'))
    print(' sweep done; min_floor_pass', out['min_floor_pass'], 'max incl', out['max_floor_incl'], flush=True)

    # B. SPA / StepM
    Bn = 2000
    out['spa_full'] = spa_stepm(X, list(range(60)), Bn, rng)
    out['spa_qual'] = spa_stepm(X, [k - 1 for k in qual], Bn, rng)
    out['spa_floor_gt0'] = spa_stepm(X, [k - 1 for k in allk if cagr[k] > 0], Bn, rng)
    print(' spa full', {k: v for k, v in out['spa_full'].items() if k != 'rejected_cols'}, flush=True)
    print(' spa qual', {k: v for k, v in out['spa_qual'].items() if k != 'rejected_cols'}, flush=True)
    out['winner_in_stepm_full'] = (w - 1) in out['spa_full']['rejected_cols']
    out['winner_in_stepm_qual'] = (w - 1) in out['spa_qual']['rejected_cols']

    # C. rescreened bootstrap (screen re-applied in each draw, demeaned null, top-n by CAGR)
    Xd = X - X.mean(axis=0); Ld = np.log1p(Xd)
    nq = len(qual); NR = 5000
    p_top = np.empty(NR); p_top1 = np.empty(NR); p_max = np.empty(NR)
    for i in range(NR):
        idx = stationary_idx(rng, T, 20)
        cg = Ld[idx].sum(axis=0); s = sharpe(Xd[idx])
        order = np.argsort(-cg)
        p_top[i] = s[order[:max(nq, 1)]].max(); p_top1[i] = s[order[0]]; p_max[i] = s.max()
    out['rescreen'] = dict(n_screen=nq, p_topn_maxsr=float((p_top >= SR[w - 1]).mean()), p_top1_cagr=float((p_top1 >= SR[w - 1]).mean()),
                           p_full_maxsr=float((p_max >= SR[w - 1]).mean()), mean_null_sd=None)
    print(' rescreen', out['rescreen'], flush=True)

    # D. effective trials
    C = np.corrcoef(X.T); rho = float(C[np.triu_indices(60, 1)].mean())
    ev = np.linalg.eigvalsh(C); pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    dist = np.sqrt(0.5 * (1 - C)); np.fill_diagonal(dist, 0)
    Zl = linkage(squareform(dist, checks=False), 'average')
    from sklearn.metrics import silhouette_score
    best = None
    for K in range(2, 11):
        lab = fcluster(Zl, K, 'maxclust')
        if len(set(lab)) < 2: continue
        sc = silhouette_score(dist, lab, metric='precomputed')
        if best is None or sc > best[1]: best = (K, sc)
    keff_bl = rho + (1 - rho) * 60; keff_de = 60 / (1 + 59 * rho)
    def dsr_at(Kn):
        return psr(sd_all * h(Kn)) if Kn > 1.5 else None
    out['keff'] = dict(rho=rho, bl2014=keff_bl, dsr_bl2014=dsr_at(keff_bl), part_ratio=pr, dsr_pr=dsr_at(pr), design_effect=keff_de, dsr_de=dsr_at(keff_de),
                       hier_K=best[0] if best else None, hier_sil=float(best[1]) if best else None, dsr_hier=dsr_at(best[0]) if best else None)
    print(' keff', out['keff'], flush=True)

    # E. validator-computable lower bound: L_noise = kappa * sigma_hat * sqrt(1-rho_bar)
    kappa = 1 - 1.645 / np.sqrt(2 * 59)
    thr = star / h(60)
    Lrows = {}
    for rr in (0.5, 0.6, 0.7, 0.8, rho):
        L = kappa * sig_hat * np.sqrt(1 - rr)
        Lrows['%.3f' % rr] = dict(L=float(L), L_over_thr=float(L / thr), dsr_at_L=psr(L * h(60)))
    # empirical noise-only dispersion from demeaned bootstrap
    nd = np.array([np.std(sharpe(Xd[stationary_idx(rng, T, 20)]), ddof=1) for _ in range(2000)])
    out['noise_floor'] = dict(kappa=float(kappa), thr=float(thr), rows=Lrows, boot_sd_mean=float(nd.mean()), boot_sd_q05=float(np.quantile(nd, 0.05)),
                              formula_sd_rho_obs=float(sig_hat * np.sqrt(1 - rho)), sd_all=sd_all)
    print(' noise floor', out['noise_floor'], flush=True)
    RES[name] = out

json.dump(RES, open(WORK / 'calc10_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved calc10_out.json')
