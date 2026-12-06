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
    rng = np.random.default_rng(20261207)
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

T = 2431; N = 60
rngc = np.random.default_rng(20261208)
kap = 1 - 1.645 / np.sqrt(2 * (N - 1))


def design_params(des):
    return {'equi': (0.71, 0.0, 0.29, 1), 'cluster2': (0.55, 0.30, 0.15, 2), 'cluster6': (0.65, 0.20, 0.15, 6),
            'chain15x4': (0.60, 0.35, 0.05, 15), 'equi_t5': (0.71, 0.0, 0.29, 1)}[des]


def draw(des, tau, rng):
    a, b, d, k = design_params(des)
    if des == 'equi_t5':
        g = rng.standard_t(5, (T, 1)) / np.sqrt(5 / 3); e = rng.standard_t(5, (T, N)) / np.sqrt(5 / 3); Z = np.sqrt(a) * g + np.sqrt(d) * e
    else:
        g = rng.standard_normal((T, 1)); e = rng.standard_normal((T, N))
        Z = np.sqrt(a) * g + np.sqrt(d) * e
        if k > 1:
            c = rng.standard_normal((T, k)); Z = Z + np.sqrt(b) * np.repeat(c, N // k, axis=1)
    return Z + tau * rng.standard_normal(N)


def pop_rho(des):
    a, b, d, k = design_params(des)
    if k == 1: return a
    size = N // k
    fw = (size - 1) / (N - 1)
    return fw * (a + b) + (1 - fw) * a


Cres = {}
sig = 1.0 / np.sqrt(T - 1)
for des in ('equi', 'equi_t5', 'cluster2', 'cluster6', 'chain15x4'):
    rho = pop_rho(des)
    for tau in (0.0, 0.005, 0.0135):
        ratio = np.empty(REPS)
        for i in range(REPS):
            Xs = draw(des, tau, rngc)
            SRs = Xs.mean(0) / Xs.std(0, ddof=1)
            ratio[i] = SRs.std(ddof=1) / (sig * np.sqrt(1 - rho))
        Cres['%s_tau%.4f' % (des, tau)] = dict(rho_pop=rho, kappa=kap, cov_at_kappa=float((ratio >= kap).mean()), cov_at_1=float((ratio >= 1).mean()),
                                              kappa_needed_95=float(np.quantile(ratio, 0.05)), mean_ratio=float(ratio.mean()))
        print('C', des, tau, {k: round(v, 3) for k, v in Cres['%s_tau%.4f' % (des, tau)].items()}, flush=True)
OUT['validator_size'] = Cres

VOL = 0.143; VD = 0.5; ANN = 252.0
WORLDS = {'null': (0.0, 0.0, 'equi'), 'premium': (0.0315, 0.0, 'equi'), 'skill_mid': (0.0315, 0.0135, 'equi'),
          'premium_cluster6': (0.0315, 0.0, 'cluster6'), 'skill_mid_cluster6': (0.0315, 0.0135, 'cluster6'),
          'skill_mid_chain': (0.0315, 0.0135, 'chain15x4')}
Dres = {}
rngd = np.random.default_rng(20261209)
for wn, (s0, tau, des) in WORLDS.items():
    r3 = []; r7 = []
    for i in range(REPS):
        Z = draw(des, 0.0, rngd)
        sg = (VOL / np.sqrt(ANN)) * np.exp(VD * rngd.standard_normal(N) - VD ** 2 / 2)
        S = s0 + tau * rngd.standard_normal(N)
        Xs = sg * (S + Z)
        cg = np.log1p(Xs).sum(axis=0)
        SRs = Xs.mean(0) / Xs.std(0, ddof=1)
        order = np.argsort(-cg); sda = SRs.std(ddof=1)
        r3.append(SRs[order[:3]].std(ddof=1) / sda); r7.append(SRs[order[:7]].std(ddof=1) / sda)
    r3 = np.array(r3); r7 = np.array(r7)
    Dres[wn] = dict(top3_mean=float(r3.mean()), top3_q05=float(np.quantile(r3, .05)), top3_q50=float(np.median(r3)), p_top3_le_0160=float((r3 <= 0.160).mean()),
                    top7_mean=float(r7.mean()), top7_q05=float(np.quantile(r7, .05)), top7_q50=float(np.median(r7)), p_top7_le_0257=float((r7 <= 0.257).mean()))
    print('D', wn, {k: round(v, 3) for k, v in Dres[wn].items()}, flush=True)
OUT['narrowness'] = Dres
OUT['meta'] = dict(NB=NB, REPS=REPS, seconds=time.time() - t0)
json.dump(OUT, open(WORK / 'calc17_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved calc17_out.json', round(time.time() - t0), 's')
