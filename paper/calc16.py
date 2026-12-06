# -*- coding: utf-8 -*-
# calc16: (i) original (no-HAC) DSR; (ii) Sharpe-maximiser DSR as reference; (iii) winner SR_hat, sigma_hat, sr0*;
# (iv) out-of-log L demonstration (L = smallest sd_all among the OTHER logs); (v) window pass counts with raw counts.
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


OUT = {}; DATA = {}
for name, d in T_DIR.items():
    repo = root / d
    os.chdir(repo)
    spec = importlib.util.spec_from_file_location('c16_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['c16_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    wi = WIN[name] - 1; rw = X[:, wi]
    SR = X.mean(axis=0) / (X.std(axis=0, ddof=1) + 1e-10)
    sd_all = float(SR.std(ddof=1))
    diag = mod.calc_psr_diagnostics(rw, sr_benchmark=0.0)
    sr_hat = float(diag['sample_sharpe'])
    psr_hac = lambda x, c: float(mod.calc_psr(x, sr_benchmark=float(c)))
    psr_iid = lambda x, c: float(mod.calc_psr(x, sr_benchmark=float(c), hac_max_lag=0))
    # sigma_hat from the HAC PSR: z = (sr - c)/sigma  => sigma = (sr - c)/z at c = 0
    z0 = stats.norm.ppf(psr_hac(rw, 0.0)); sigma_hat = sr_hat / z0
    star = sr_hat - sigma_hat * stats.norm.ppf(0.95)
    # check star by bisection
    a, b = 0.0, 0.2
    for _ in range(60):
        m = (a + b) / 2
        if psr_hac(rw, m) > 0.95: a = m
        else: b = m
    o = dict(sr_hat=sr_hat, sigma_hat_hac=float(sigma_hat), sr0_star=float(star), sr0_star_bisect=a, sd_all=sd_all,
             hac_variance_ratio=float(diag['hac_variance_ratio']), hac_lag=int(diag['hac_lag']), sigma_iid_bldp=float(sr_hat / stats.norm.ppf(psr_iid(rw, 0.0))))
    sr0_full = sd_all * h(60)
    o['dsr_full_hac'] = psr_hac(rw, sr0_full); o['dsr_full_original_nohac'] = psr_iid(rw, sr0_full)
    # Sharpe maximiser
    km = int(np.argmax(SR)); xm = X[:, km]
    o['sharpe_max'] = dict(round=km + 1, daily_sr=float(SR[km]), dsr_full_hac=psr_hac(xm, sr0_full), dsr_full_nohac=psr_iid(xm, sr0_full))
    n_pass_full = int(sum(psr_hac(X[:, k], sr0_full) > 0.95 for k in range(60)))
    o['n_candidates_dsr_gt_095_full'] = n_pass_full
    OUT[name] = o; DATA[name] = (sd_all, star, h(60))
    print('=====', name, json.dumps(o, default=float), flush=True)
# out-of-log L: smallest sd_all among the other two logs
for name in T_DIR:
    L = min(DATA[k][0] for k in DATA if k != name)
    sd_all, star, h60 = DATA[name]; thr = star / h60
    OUT[name]['out_of_log_L'] = dict(L=L, thr=thr, ratio=L / thr, triggers=bool(L * h60 > star))
    print(name, 'out-of-log L=%.5f thr=%.5f ratio=%.2f' % (L, thr, L / thr), flush=True)
# windows (n>=2) with raw counts
for name in T_DIR:
    dfw = pd.read_csv(WORK / 'calc2_out' / f'{name}_windows.csv')
    d2 = dfw[dfw['n'] >= 2]
    OUT[name]['windows'] = dict(total_n_ge2=int(len(d2)), pass_n_ge2=int((d2['dsr'] > 0.95).sum()), max_len_pass=int(d2.loc[d2['dsr'] > 0.95, 'n'].max()) if (d2['dsr'] > 0.95).any() else None)
    print(name, OUT[name]['windows'], flush=True)
json.dump(OUT, open(WORK / 'calc16_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved calc16_out.json')
