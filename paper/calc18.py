# -*- coding: utf-8 -*-
# calc17: responses to both referee reports (round 2)
#  A. Selection bootstrap with the screen genuinely applied.
#     null0 : every candidate demeaned (zero true Sharpe) -> 12% floor unattainable, winner rule (highest CAGR) is the only active screen
#     nullS : common-Sharpe null (every candidate gets the cross-sectional mean observed daily Sharpe x its own vol) -> 12% floor + highest-CAGR rule applied
#  B. Adaptive-search sensitivity: collapse near-duplicate candidates (corr > thr, connected components) into one trial; N* = largest N with full-set DSR > .95
#  C. Validator condition: size of L = kappa*sigma*sqrt(1-rho) under equicorrelated / clustered / chained designs
#  D. Narrowness: position of the observed sd_S/sd_all among simulated ratios for top-3 and top-7 sets
import sys, json, pathlib, importlib.util, os, time
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats
from scipy.sparse.csgraph import connected_components

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
G = 0.5772156649
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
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
    spec = importlib.util.spec_from_file_location('c17_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['c17_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    rows = [json.loads(l) for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8') if l.strip()]
    rep = {int(str(r['round_id']).lstrip('Rr_')): r['metrics']['ann_return'] for r in rows}
    repv = np.array([rep[k] for k in range(1, 61)])
    qual = sorted(int(str(r['round_id']).lstrip('Rr_')) for r in rows if r.get('hard_constraints_passed'))
    w = WIN[name]; wi = w - 1; rw = X[:, wi]
    SR = sharpe(X); sd_all = float(SR.std(ddof=1))
    psr = lambda c: float(mod.calc_psr(rw, sr_benchmark=float(c)))
    a, b = 0.0, 0.2
    for _ in range(60):
        m = (a + b) / 2
        if psr(m) > 0.95: a = m
        else: b = m
    star = a
    o = dict(winner=w, qual=qual, winner_is_top_cagr_among_qualified=bool(w == max(qual, key=lambda k: rep[k])),
             winner_is_top_cagr_all60=bool(w == int(np.argmax(repv)) + 1), winner_cagr_repo=float(repv[wi]), sr0_star=star, sd_all=sd_all)
    nstar = 1
    for N in range(2, 100000):
        if sd_all * h(N) < star: nstar = N
        else: break
    o['N_star_full_sd'] = nstar
    rng = np.random.default_rng(20261301)
    sw = SR[wi]
    Xd = X - X.mean(axis=0)
    vol = X.std(axis=0, ddof=1)
    sbar = float(SR.mean())
    XS = Xd + sbar * vol
    res = {}
    for label, Z in (('null0', Xd), ('nullS', XS)):
        ge_top1 = 0; ge_floor = 0; nonempty = 0; ge_max = 0; ge_topn = 0
        nq = len(qual)
        for i in range(NB):
            idx = stationary_idx(rng, T, 20)
            Zb = Z[idx]
            cg = np.exp(np.log1p(Zb).sum(axis=0) * 252.0 / T) - 1
            s = sharpe(Zb)
            order = np.argsort(-cg)
            ge_top1 += s[order[0]] >= sw
            ge_max += s.max() >= sw
            ge_topn += s[order[:max(nq, 1)]].max() >= sw
            surv = np.where(cg > 0.12)[0]
            if len(surv):
                nonempty += 1
                wb = surv[np.argmax(cg[surv])]
                ge_floor += s[wb] >= sw
        res[label] = dict(p_max_sharpe=ge_max / NB, p_top1_cagr_all60=ge_top1 / NB, p_topn_cagr_maxsr=ge_topn / NB,
                          p_floor12_then_top_cagr=ge_floor / NB, share_draws_with_survivor=nonempty / NB,
                          p_floor12_given_survivor=(ge_floor / nonempty) if nonempty else None)
    o['bootstrap'] = res; o['common_sharpe_daily'] = sbar
    print('=====', name, 'A done', round(time.time() - t0), 's', json.dumps(res, default=float), flush=True)
    C = np.corrcoef(X.T)
    for thr in (0.95, 0.90):
        adj = (C > thr).astype(int)
        nc, lab = connected_components(adj, directed=False)
        reps_idx = []
        for c in range(nc):
            mem = np.where(lab == c)[0]
            reps_idx.append(wi if wi in mem else int(mem[np.argmax(repv[mem])]))
        reps_idx = sorted(reps_idx); Nn = len(reps_idx)
        sdr = float(SR[reps_idx].std(ddof=1)); dsr_c = psr(sdr * h(Nn)) if Nn > 1 else None
        cnt = 0
        for i in range(NB):
            idx = stationary_idx(rng, T, 20)
            Zb = Xd[idx][:, reps_idx]
            cg = np.log1p(Zb).sum(axis=0)
            s = sharpe(Zb)
            cnt += s[np.argmax(cg)] >= sw
        o['collapse_%.2f' % thr] = dict(N_eff=Nn, sd_reps=sdr, dsr_full_collapsed=dsr_c, p_top1_cagr_boot=cnt / NB,
                                       cluster_sizes=sorted(np.bincount(lab).tolist(), reverse=True)[:8])
        print('  collapse', thr, o['collapse_%.2f' % thr], flush=True)
    if name == 'claude':
        reps_idx = [k - 1 for k in range(1, 61) if k not in (54, 56, 58)]
        Nn = len(reps_idx); sdr = float(SR[reps_idx].std(ddof=1))
        cnt = 0
        for i in range(NB):
            idx = stationary_idx(rng, T, 20)
            Zb = Xd[idx][:, reps_idx]; cg = np.log1p(Zb).sum(axis=0); s = sharpe(Zb)
            cnt += s[np.argmax(cg)] >= sw
        o['collapse_chain_54_56_58_59'] = dict(N_eff=Nn, sd_reps=sdr, dsr_full_collapsed=psr(sdr * h(Nn)), p_top1_cagr_boot=cnt / NB)
        print('  chain', o['collapse_chain_54_56_58_59'], flush=True)
    OUT[name] = o

OUT['meta'] = dict(NB=NB, seconds=time.time() - t0)
json.dump(OUT, open(WORK / 'calc18_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved calc18_out.json', round(time.time() - t0), 's')
