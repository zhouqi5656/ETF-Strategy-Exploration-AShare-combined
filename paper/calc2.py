# -*- coding: utf-8 -*-
import sys, json, pathlib, importlib.util, os, inspect
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats

root = pathlib.Path(__file__).resolve().parent.parent
out_dir = pathlib.Path(__file__).resolve().parent / 'calc2_out'
out_dir.mkdir(exist_ok=True)
T = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
G = 0.5772156649


def h(n):
    return (1 - G) * stats.norm.ppf(1 - 1 / n) + G * stats.norm.ppf(1 - 1 / (n * np.e))


R = {}
for name, d in T.items():
    repo = root / d
    os.chdir(repo)
    spec = importlib.util.spec_from_file_location('prep2_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules['prep2_' + name] = mod
    spec.loader.exec_module(mod)
    if name == 'claude':
        try:
            print('--- calc_psr source (claude) ---')
            print(inspect.getsource(mod.calc_psr))
            print(inspect.getsource(mod.calc_dsr))
        except Exception as e:
            print('getsource failed', e)
    cdir = repo / 'outputs' / 'cscv_pbo_60'
    print('=====', name, 'cscv_pbo_60 files:', sorted(p.name for p in cdir.iterdir()))
    M = pd.read_csv(cdir / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    rows = [json.loads(l) for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8') if l.strip()]
    qual = sorted(r['round_id'] for r in rows if r.get('hard_constraints_passed'))
    cagr = {r['round_id']: r['metrics']['ann_return'] for r in rows}
    SR = np.array([M[k].mean() / (M[k].std(ddof=1) + 1e-10) for k in range(1, 61)])
    w = WIN[name]
    rw = M[w].to_numpy()

    def psr0(x):
        return float(mod.calc_psr(rw, sr_benchmark=x))

    sd_all = float(np.std(SR, ddof=1))
    sr0_full = sd_all * h(60)
    lo, hi = 0.0, 0.2
    for _ in range(60):
        mid = (lo + hi) / 2
        if psr0(mid) > 0.95:
            lo = mid
        else:
            hi = mid
    star = lo

    def sr0(ks):
        if len(ks) < 2:
            return 0.0
        return float(np.std(SR[[k - 1 for k in ks]], ddof=1) * h(len(ks)))

    # 1. corrected critical ratio: pass iff sd_S/sd_all < (star/sr0_full)*h(60)/h(n)
    crit_true = {n: float(star / sr0_full * h(60) / h(n)) for n in range(2, 61)}
    # 2. full-set dispersion lower bound
    chi_lo = float(sd_all * np.sqrt(59 / stats.chi2.ppf(0.975, 59)))
    chi_lo90 = float(sd_all * np.sqrt(59 / stats.chi2.ppf(0.95, 59)))
    rng = np.random.default_rng(20261205)
    bs_c = [float(np.std(rng.choice(SR, 60, replace=True), ddof=1)) for _ in range(5000)]
    X = M[list(range(1, 61))].to_numpy()
    nT = X.shape[0]
    B = 20
    nb = int(np.ceil(nT / B))
    bs_d = []
    for _ in range(1000):
        st = rng.integers(0, nT - B + 1, nb)
        idx = np.concatenate([np.arange(s, s + B) for s in st])[:nT]
        Xb = X[idx]
        sb = Xb.mean(0) / (Xb.std(0, ddof=1) + 1e-10)
        bs_d.append(float(np.std(sb, ddof=1)))
    lb = dict(sd_all=sd_all, chi2_95_lower=chi_lo, chi2_90_lower_onesided=chi_lo90,
              boot_cand_p5=float(np.percentile(bs_c, 5)), boot_cand_p2_5=float(np.percentile(bs_c, 2.5)),
              boot_day_p5=float(np.percentile(bs_d, 5)), boot_day_p2_5=float(np.percentile(bs_d, 2.5)))
    # qualified-set ratio vs lower bound, and pass under lower bound
    qd = {}
    if len(qual) > 1:
        sdq = float(np.std(SR[[k - 1 for k in qual]], ddof=1))
        qd = dict(n=len(qual), sdq=sdq, ratio_point=sdq / sd_all, crit_true=crit_true[len(qual)],
                  ratio_vs_lower_boot_day=sdq / lb['boot_day_p5'],
                  ratio_vs_lower_chi2=sdq / lb['chi2_90_lower_onesided'],
                  pass_under_lower_boot_day=bool(sdq / lb['boot_day_p5'] < crit_true[len(qual)]),
                  pass_under_lower_chi2=bool(sdq / lb['chi2_90_lower_onesided'] < crit_true[len(qual)]))
    # 3. per-subset DSR arrays
    allk = list(range(1, 61))
    W = []
    for a in range(1, w + 1):
        for b in range(w, 61):
            if (a, b) == (1, 60):
                continue
            ks = list(range(a, b + 1))
            s0 = sr0(ks)
            W.append((a, b, len(ks), s0, psr0(s0)))
    pd.DataFrame(W, columns=['a', 'b', 'n', 'sr0', 'dsr']).to_csv(out_dir / f'{name}_windows.csv', index=False)
    tk = []
    for lab, key in (('cagr', lambda k: -cagr[k]), ('sharpe', lambda k: -SR[k - 1])):
        order = sorted(allk, key=key)
        rank = order.index(w) + 1
        for k in range(max(rank, 2), 61):
            s0 = sr0(order[:k])
            tk.append((lab, k, s0, psr0(s0)))
    pd.DataFrame(tk, columns=['rule', 'k', 'sr0', 'dsr']).to_csv(out_dir / f'{name}_topk.csv', index=False)
    rs = []
    others = [k for k in allk if k != w]
    rng2 = np.random.default_rng(20260904)
    for n in (2, 3, 5, 7, 10, 16, 20, 30, 45):
        for _ in range(2000):
            ks = [w] + list(rng2.choice(others, n - 1, replace=False))
            s0 = sr0(ks)
            rs.append((n, s0, psr0(s0)))
    pd.DataFrame(rs, columns=['n', 'sr0', 'dsr']).to_csv(out_dir / f'{name}_random.csv', index=False)
    # 4. DSR at rf-free baseline check and sensitivity: sd_all lower bound threshold -> DSR with lower-bound sr0
    dsr_lb = psr0(lb['boot_day_p5'] * h(60))
    R[name] = dict(winner=w, qual=qual, star=star, sr0_full=sr0_full, crit_true=crit_true, lb=lb, qual_vs_lb=qd,
                   dsr_full_at_lb=dsr_lb,
                   n_windows=len(W), n_topk=len(tk), n_random=len(rs))
    print(name, 'star=%.5f sr0_full=%.5f' % (star, sr0_full), 'lb', {k: round(v, 5) for k, v in lb.items()})
    print('  qual_vs_lb', qd)
    print('  crit_true sample', {n: round(crit_true[n], 4) for n in (2, 3, 7, 16, 30, 60)})
    print('  DSR with sr0 from day-bootstrap 5th pct sd:', round(dsr_lb, 4))

json.dump(R, open(out_dir / 'calc2_results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved')
