# -*- coding: utf-8 -*-
import sys, json, pathlib, importlib.util, os, hashlib
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats
root = pathlib.Path(__file__).resolve().parent.parent
T = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
G = 0.5772156649
def h(n):
    return (1 - G) * stats.norm.ppf(1 - 1 / n) + G * stats.norm.ppf(1 - 1 / (n * np.e))
RES = {}
ALL = {}
for name, d in T.items():
    repo = root / d
    os.chdir(repo)
    spec = importlib.util.spec_from_file_location('prep_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['prep_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    ALL[name] = M
    rows = [json.loads(l) for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8') if l.strip()]
    qual = sorted(r['round_id'] for r in rows if r.get('hard_constraints_passed'))
    cagr = {r['round_id']: r['metrics']['ann_return'] for r in rows}
    SR = np.array([M[k].mean() / (M[k].std(ddof=1) + 1e-10) for k in range(1, 61)])
    w = WIN[name]; rw = M[w].to_numpy()
    def psr0(x): return float(mod.calc_psr(rw, sr_benchmark=x))
    var_all = float(np.var(SR, ddof=1)); sd_all = float(np.sqrt(var_all))
    chk = float(mod.calc_dsr(rw, 60, var_all)); chk2 = psr0(sd_all * h(60))
    lo, hi = 0.0, 0.2
    for _ in range(60):
        mid = (lo + hi) / 2
        if psr0(mid) > 0.95: lo = mid
        else: hi = mid
    star = lo
    def sr0(ks):
        if len(ks) < 2: return 0.0
        return float(np.sqrt(np.var(SR[[k - 1 for k in ks]], ddof=1)) * h(len(ks)))
    def info(ks):
        n = len(ks); sd = float(np.sqrt(np.var(SR[[k - 1 for k in ks]], ddof=1))) if n > 1 else float('nan')
        s0 = sr0(ks)
        return dict(n=n, sd=sd, ratio=sd / sd_all if n > 1 else None, crit=float(h(60) / h(n)) if n > 1 else None, sr0=s0, dsr=psr0(s0), passes=bool(s0 < star))
    out = dict(winner=w, qual=qual, sd_all=sd_all, var_all=var_all, sr0_full=sd_all * h(60), sr0_star=star,
               dsr_check=[chk, chk2], psr_win=psr0(0.0), win_sr_daily=float(SR[w - 1]), win_sr_ann=float(SR[w - 1] * np.sqrt(252)),
               win_cagr=cagr[w], dsr_full=psr0(sd_all * h(60)))
    allk = list(range(1, 61))
    sets = {'full': allk, 'qual': qual, 'late_R45_60': list(range(45, 61)), 'early_R1_10': list(range(1, 11)), 'mid_R11_44': list(range(11, 45))}
    out['sets'] = {k: info(v) for k, v in sets.items() if w in v or k.startswith(('early', 'mid'))}
    # windows containing w, excluding the full window
    W = []
    for a in range(1, w + 1):
        for b in range(w, 61):
            if (a, b) == (1, 60): continue
            ks = list(range(a, b + 1)); W.append((a, b, len(ks), sr0(ks) < star))
    Wd = pd.DataFrame(W, columns=['a', 'b', 'n', 'ok'])
    out['windows'] = dict(total=len(Wd), expected=w * (61 - w) - 1, pass_n=int(Wd.ok.sum()), pass_frac=float(Wd.ok.mean()),
        pass_frac_n_ge2=float(Wd[Wd.n >= 2].ok.mean()), n1_only=int((Wd.n == 1).sum()),
        by_size={lab: [int(((Wd.n >= lo_) & (Wd.n <= hi_)).sum()), float(Wd[(Wd.n >= lo_) & (Wd.n <= hi_)].ok.mean()) if ((Wd.n >= lo_) & (Wd.n <= hi_)).any() else None] for lab, lo_, hi_ in (('2-5', 2, 5), ('6-15', 6, 15), ('16-30', 16, 30), ('31-59', 31, 59))},
        min_pass_n_ge2=int(Wd[(Wd.ok) & (Wd.n >= 2)].n.min()) if ((Wd.ok) & (Wd.n >= 2)).any() else None,
        max_pass_n=int(Wd[Wd.ok].n.max()))
    # top-k by CAGR and by Sharpe (winner must be included)
    for lab, key in (('cagr', lambda k: -cagr[k]), ('sharpe', lambda k: -SR[k - 1])):
        order = sorted(allk, key=key); rank = order.index(w) + 1
        ok = []
        for k in range(max(rank, 2), 61):
            ks = order[:k]; ok.append((k, bool(sr0(ks) < star)))
        out['top_' + lab] = dict(win_rank=rank, pass_k=[k for k, o in ok if o], n_k=len(ok), frac=float(np.mean([o for _, o in ok])) if ok else None)
    # random subsets containing winner
    rng = np.random.default_rng(20260904)
    others = [k for k in allk if k != w]
    rs = {}
    for n in (2, 3, 5, 7, 10, 16, 20, 30, 45):
        hit = 0; vals = []
        for _ in range(10000):
            ks = [w] + list(rng.choice(others, n - 1, replace=False))
            s0 = sr0(ks); hit += s0 < star; vals.append(s0)
        rs[n] = dict(frac=hit / 10000, med_sr0=float(np.median(vals)))
    out['random'] = rs
    # path: cumulative sets 1..k
    path = []
    for k in range(w, 61):
        ks = list(range(1, k + 1)); path.append((k, psr0(sr0(ks))))
    out['path'] = dict(at_win=path[0][1], max=max(p for _, p in path), min=min(p for _, p in path), at60=path[-1][1])
    # effective trials
    C = M.corr().to_numpy(); rho = float(C[np.triu_indices(60, 1)].mean()); keff = rho + (1 - rho) * 60
    out['keff'] = dict(rho=rho, keff=keff, dsr=psr0(sd_all * h(keff)))
    # decomposition lnSR0: qualified vs full
    if len(qual) > 1:
        sdq = float(np.sqrt(np.var(SR[[k - 1 for k in qual]], ddof=1)))
        tot = np.log(sd_all * h(60)) - np.log(sdq * h(len(qual))); ps = np.log(sd_all / sdq); pn = np.log(h(60) / h(len(qual)))
        out['decomp'] = dict(total=float(tot), disp=float(ps), n=float(pn), disp_share=float(ps / tot))
    # single-factor swaps (N from one set, var from the other)
    if len(qual) > 1:
        vq = float(np.var(SR[[k - 1 for k in qual]], ddof=1))
        out['swap'] = dict(N60_varQ=psr0(np.sqrt(vq) * h(60)), Nq_varAll=psr0(sd_all * h(len(qual))))
    # candidates passing under full-set threshold
    cp = []
    for k in allk:
        if float(mod.calc_psr(M[k].to_numpy(), sr_benchmark=sd_all * h(60))) >= 0.95: cp.append(k)
    out['full_pass'] = cp
    out['full_pass_qual'] = [k for k in cp if k in qual]
    RES[name] = out
    print('=====', name, 'w=R%d' % w, 'check', round(chk, 5), round(chk2, 5), 'sr0*=%.5f sr0_full=%.5f' % (star, sd_all * h(60)))
    for k, v in out['sets'].items(): print('  set', k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    print('  windows', out['windows'])
    print('  top_cagr', out['top_cagr']); print('  top_sharpe', out['top_sharpe'])
    print('  random', {n: v['frac'] for n, v in rs.items()})
    print('  path', out['path']); print('  keff', out['keff']); print('  decomp', out.get('decomp')); print('  swap', out.get('swap'))
    print('  full-set passers', cp, 'qualified among them', out['full_pass_qual'])
# pooled 180
print('===== pooled 180 =====')
SR180 = {}
for name, M in ALL.items():
    for k in range(1, 61): SR180[(name, k)] = (M[k].mean() / (M[k].std(ddof=1) + 1e-10), hashlib.md5(np.round(M[k].to_numpy(), 12).tobytes()).hexdigest())
sr = np.array([v[0] for v in SR180.values()]); uniq = {}
for key, (s, hh) in SR180.items(): uniq.setdefault(hh, s)
sru = np.array(list(uniq.values()))
for lab, arr in (('180', sr), ('unique %d' % len(sru), sru)):
    n = len(arr); sd = float(np.std(arr, ddof=1)); s0 = sd * h(n)
    row = {}
    for name in T:
        repo = root / T[name]; mod = sys.modules['prep_' + name]; rw = ALL[name][WIN[name]].to_numpy()
        row[name] = float(mod.calc_psr(rw, sr_benchmark=s0))
    print(lab, 'n=%d sd=%.5f sr0=%.5f' % (n, sd, s0), 'winner DSR', row)
    RES['pooled_' + lab.split()[0]] = dict(n=n, sd=sd, sr0=s0, dsr=row)
json.dump(RES, open(pathlib.Path(__file__).resolve().parent / 'results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved')
