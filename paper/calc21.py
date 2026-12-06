# -*- coding: utf-8 -*-
# calc21: verification pass before rewriting
#  (i) exact rho_bar, K_eff, DSR(K_eff); (ii) noise-only dispersion (4,000 demeaned 20-day block draws) and DSRs with it
#  (iii) annualised in-sample Sharpe of the winners; (iv) sigma_hat, sr0*, thr; (v) dump sim3 rows used in Section 4.3
import sys, json, pathlib, importlib.util, os, time
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
G = 0.5772156649
t0 = time.time()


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


OUT = {}
for name, d in T_DIR.items():
    repo = root / d; os.chdir(repo)
    spec = importlib.util.spec_from_file_location('c21_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['c21_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    wi = WIN[name] - 1; rw = X[:, wi]
    SR = sharpe(X); sd_all = float(SR.std(ddof=1))
    psr = lambda c: float(mod.calc_psr(rw, sr_benchmark=float(c)))
    a, b = 0.0, 0.2
    for _ in range(60):
        m = (a + b) / 2
        if psr(m) > 0.95: a = m
        else: b = m
    star = a; thr = star / h(60)
    C = np.corrcoef(X.T); rho = float(C[np.triu_indices(60, 1)].mean())
    keff = rho + (1 - rho) * 60
    rng = np.random.default_rng(20261601)
    Xd = X - X.mean(axis=0)
    nd = np.array([np.std(sharpe(Xd[stationary_idx(rng, T, 20)]), ddof=1) for _ in range(4000)])
    ndm = float(nd.mean())
    o = dict(T=T, rho_bar=rho, K_eff=keff, sd_all=sd_all, sr0_star=star, thr=thr,
             sr_daily=float(SR[wi]), sr_annual=float(SR[wi] * np.sqrt(252)),
             dsr_full=psr(sd_all * h(60)), dsr_keff=psr(sd_all * h(keff)),
             noise_sd_mean=ndm, noise_sd_median=float(np.median(nd)), dsr_noise=psr(ndm * h(60)), dsr_noise_keff=psr(ndm * h(keff)),
             sd_all_over_noise=sd_all / ndm)
    OUT[name] = o
    print(name, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items()}), round(time.time() - t0), 's', flush=True)

# sim3 rows used in Section 4.3
for fn in ('sim3_out.json', 'sim3_out_reps1000.json'):
    p = WORK / fn
    if not p.exists():
        print(fn, 'missing'); continue
    S = json.load(open(p, encoding='utf-8'))
    print('=====', fn, 'meta', S.get('meta', {}).get('reps'))
    for scen in ('null', 'premium', 'skill_lo', 'skill_mid', 'skill_hi'):
        if scen not in S: continue
        for sk in ('floor0.12', 'floor0.10', 'floor0.08', 'topk3.00', 'topk7.00'):
            v = S[scen].get(sk)
            if v:
                print('  %-9s %-9s valid=%s r=%s | pass all %.3f count %.3f rand %.3f scr %.3f | n0 %.2f n1 %.2f' % (
                    scen, sk, v['valid_n_ge2'], None if v['r_mean'] is None else round(v['r_mean'], 3), v['pass_all'], v['pass_count_only'],
                    v['pass_rand_subset'], v['pass_screened'], v['p_n0'], v['p_n1']))
json.dump(OUT, open(WORK / 'calc21_out.json', 'w', encoding='utf-8'), indent=1, default=float)
print('saved calc21_out.json')
