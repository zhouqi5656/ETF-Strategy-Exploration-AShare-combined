# -*- coding: utf-8 -*-
# calc22: rho* threshold at which the correlation-floor validator fires, for kappa in {0.849, 0.750, 0.650}
#  thr = sr0*/h(60); sigma_hat = implied PSR slope (Lemma check, as in verify_r1); rho* = 1 - (thr/(kappa*sigma_hat))^2
#  fires_at_observed_rho  <=>  rho_bar < rho*  (equivalently kappa*sigma_hat*sqrt(1-rho_bar) > thr)
import sys, json, pathlib, importlib.util, os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
KAPPAS = (0.849, 0.750, 0.650)
G = 0.5772156649


def h(n):
    return (1 - G) * stats.norm.ppf(1 - 1 / n) + G * stats.norm.ppf(1 - 1 / (n * np.e))


OUT = {}
for name, d in T_DIR.items():
    repo = root / d; os.chdir(repo)
    spec = importlib.util.spec_from_file_location('c22_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['c22_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float)
    rw = X[:, WIN[name] - 1]
    psr = lambda c: float(mod.calc_psr(rw, sr_benchmark=float(c)))
    a, b = 0.0, 0.2
    for _ in range(60):
        m = (a + b) / 2
        if psr(m) > 0.95: a = m
        else: b = m
    star = a; thr = star / h(60)
    cs = np.linspace(max(star - 0.02, 0), star + 0.02, 5)
    zs = np.array([stats.norm.ppf(min(max(psr(c), 1e-12), 1 - 1e-12)) for c in cs])
    sig_hat = float(-1 / (np.diff(zs) / np.diff(cs)).mean())
    C = np.corrcoef(X.T); rho = float(C[np.triu_indices(60, 1)].mean())
    o = {}
    for k in KAPPAS:
        rs = 1 - (thr / (k * sig_hat)) ** 2
        o['kappa_%.3f' % k] = dict(rho_star=float(rs), fires_at_observed_rho=bool(rho < rs))
    o.update(rho_bar=rho, sigma_hat=sig_hat, thr=float(thr))
    OUT[name] = o
    print(name, json.dumps(o), flush=True)
json.dump(OUT, open(WORK / 'calc22_out.json', 'w', encoding='utf-8'), indent=1)
print('saved calc22_out.json')
