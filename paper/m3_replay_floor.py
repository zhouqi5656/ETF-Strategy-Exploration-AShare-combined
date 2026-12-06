# -*- coding: utf-8 -*-
# m3_replay_floor: referee A, M3. Selection bootstrap with the 12% CAGR floor replayed in every draw.
# Null: every candidate demeaned, then a COMMON daily premium mu added to all 60 columns (zero relative skill).
# mu = 0 reproduces the original Sec. 4.4 design (calc20: seed 20261501, 20-day stationary blocks).
# Same bootstrap indices are used for every mu (common random numbers).
# Per draw and mu we record: survivor count n_s (CAGR > 12%), and whether each statistic reaches the winner's observed Sharpe:
#   top1      : Sharpe of highest-CAGR candidate of all 60 (original row 1; with n_s>=1 equals floor-then-top-CAGR)
#   floor_max : largest Sharpe among survivors (n_s = 0 -> not reached)
#   floor_top : Sharpe of highest-CAGR survivor (n_s = 0 -> not reached)
#   fixed     : largest Sharpe within the observed qualified set (original row 4)
#   allmax    : largest Sharpe of all 60
# usage: python m3_replay_floor.py [NB] [NB_CAL]
import sys, json, pathlib, time
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
OUTD = WORK / 'outputs'; OUTD.mkdir(exist_ok=True)
LOGS = ['claude', 'chatgpt', 'deepseek']
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
SEED = 20261501; SEED_CAL = 20261601
FLOOR = 0.12; BLK = 20
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
NB_CAL = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
ANN_GRID = [0.04, 0.08, 0.10, 0.12, 0.14, 0.16]  # annual arithmetic premium, mu = a/252
t0 = time.time()


def sharpe(X):
    return X.mean(axis=0) / (X.std(axis=0, ddof=1) + 1e-10)


def stationary_idx(rng, T, mean_block):
    p = 1.0 / mean_block
    new = rng.random(T) < p; new[0] = True
    starts = rng.integers(0, T, T)
    pos = np.arange(T)
    last = np.maximum.accumulate(np.where(new, pos, 0))
    return (starts[last] + (pos - last)) % T


def survivors_draws(Xd, mu, nb, seed, T):
    rng = np.random.default_rng(seed); ns = np.empty(nb, int)
    for i in range(nb):
        Zb = Xd[stationary_idx(rng, T, BLK)] + mu
        cg = np.exp(np.log1p(Zb).sum(axis=0) * 252.0 / T) - 1
        ns[i] = (cg > FLOOR).sum()
    return ns


def calibrate(Xd, T, f, target, lo=0.0, hi=0.30 / 252, it=18):
    # f(ns) increasing in mu; same seed each step -> monotone bisection
    for _ in range(it):
        m = (lo + hi) / 2
        if f(survivors_draws(Xd, m, NB_CAL, SEED_CAL, T)) < target: lo = m
        else: hi = m
    return (lo + hi) / 2


OUT = {'meta': dict(NB=NB, NB_CAL=NB_CAL, seed=SEED, seed_cal=SEED_CAL, block=BLK, floor=FLOOR,
                    null='demeaned + common daily premium mu', reference='calc20 (mu=0)')}
for name in LOGS:
    repo = root / name
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    rows = [json.loads(l) for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8') if l.strip()]
    qual = sorted(int(str(r['round_id']).lstrip('Rr_')) for r in rows if r.get('hard_constraints_passed'))
    qi = np.array([k - 1 for k in qual]); nq = len(qi)
    SR = sharpe(X); sw = float(SR[WIN[name] - 1])
    Xd = X - X.mean(axis=0)
    cagr_obs = np.exp(np.log1p(X).sum(axis=0) * 252.0 / T) - 1
    mus = {'mu0_original': 0.0}
    for a in ANN_GRID: mus['ann%.2f' % a] = a / 252
    mus['cal_share50'] = calibrate(Xd, T, lambda ns: (ns > 0).mean(), 0.50)
    mus['cal_share80'] = calibrate(Xd, T, lambda ns: (ns > 0).mean(), 0.80)
    mus['cal_share95'] = calibrate(Xd, T, lambda ns: (ns > 0).mean(), 0.95)
    mus['cal_meann_obs'] = calibrate(Xd, T, lambda ns: ns.mean(), float(nq))
    # median-candidate CAGR matched: mu such that median demeaned+mu CAGR (full sample) equals observed median CAGR
    tgt = float(np.median(cagr_obs)); lo, hi = 0.0, 0.30 / 252
    for _ in range(50):
        m = (lo + hi) / 2
        if np.median(np.exp(np.log1p(Xd + m).sum(axis=0) * 252.0 / T) - 1) < tgt: lo = m
        else: hi = m
    mus['cal_median_cagr'] = (lo + hi) / 2
    print('=====', name, 'nq', nq, 'calibrated mu (annual):', {k: round(v * 252, 4) for k, v in mus.items()}, round(time.time() - t0), 's', flush=True)
    keys = list(mus); mv = np.array([mus[k] for k in keys]); K = len(keys)
    cnt = {s: np.zeros(K) for s in ('top1', 'floor_max', 'floor_top', 'fixed', 'allmax')}
    nsurv = np.zeros((NB, K), int)
    rng = np.random.default_rng(SEED)
    for i in range(NB):
        Zb0 = Xd[stationary_idx(rng, T, BLK)]
        mean0 = Zb0.mean(axis=0); sd = Zb0.std(axis=0, ddof=1) + 1e-10
        for j, mu in enumerate(mv):
            Zb = Zb0 + mu if mu else Zb0
            cg = np.log1p(Zb).sum(axis=0)
            s = (mean0 + mu) / sd
            hit = s >= sw
            surv = np.exp(cg * 252.0 / T) - 1 > FLOOR
            ns = int(surv.sum()); nsurv[i, j] = ns
            top = int(np.argmax(cg))
            cnt['top1'][j] += hit[top]
            cnt['fixed'][j] += hit[qi].any()
            cnt['allmax'][j] += hit.any()
            if ns:
                cnt['floor_max'][j] += hit[surv].any()
                cnt['floor_top'][j] += hit[top]
        if (i + 1) % 5000 == 0: print('  draw', i + 1, round(time.time() - t0), 's', flush=True)
    res = {}
    for j, k in enumerate(keys):
        ns = nsurv[:, j]; ne = int((ns > 0).sum())
        p = {s: float(cnt[s][j] / NB) for s in cnt}
        r = dict(mu_daily=float(mv[j]), mu_annual=float(mv[j] * 252), share_with_survivor=ne / NB,
                 n_surv_mean=float(ns.mean()), n_surv_quantiles={q: float(np.quantile(ns, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
                 n_surv_hist={str(v): int((ns == v).sum()) for v in range(0, 11)}, n_surv_gt10=int((ns > 10).sum()),
                 p_top1_all60=p['top1'], p_floor_then_maxsr=p['floor_max'], p_floor_then_topcagr=p['floor_top'],
                 p_floor_then_maxsr_given_surv=(cnt['floor_max'][j] / ne) if ne else None,
                 p_floor_then_topcagr_given_surv=(cnt['floor_top'][j] / ne) if ne else None,
                 p_fixed_qual_maxsr=p['fixed'], p_all60_maxsr=p['allmax'])
        pf = p['fixed']
        r['ratio_top1_over_fixed'] = p['top1'] / pf if pf else None
        r['ratio_floor_maxsr_over_fixed'] = p['floor_max'] / pf if pf else None
        r['ratio_floor_topcagr_over_fixed'] = p['floor_top'] / pf if pf else None
        res[k] = r
        print('  %-15s muA=%.4f surv=%.3f n=%.2f | top1 %.4f flmax %.4f fltop %.4f fixed %.4f allmax %.4f | r_top1 %s r_flmax %s' % (
            k, r['mu_annual'], r['share_with_survivor'], r['n_surv_mean'], p['top1'], p['floor_max'], p['floor_top'], pf, p['allmax'],
            None if r['ratio_top1_over_fixed'] is None else round(r['ratio_top1_over_fixed'], 2),
            None if r['ratio_floor_maxsr_over_fixed'] is None else round(r['ratio_floor_maxsr_over_fixed'], 2)), flush=True)
    OUT[name] = dict(n_qual=nq, qual=qual, winner=WIN[name], winner_sharpe_daily=sw, median_cagr_obs=tgt, results=res)
    OUT['meta']['seconds'] = time.time() - t0
    json.dump(OUT, open(OUTD / ('m3_replay_floor_out.json' if NB >= 20000 else 'm3_replay_floor_out_NB%d.json' % NB), 'w', encoding='utf-8'), indent=1)
print('done', round(time.time() - t0), 's')
