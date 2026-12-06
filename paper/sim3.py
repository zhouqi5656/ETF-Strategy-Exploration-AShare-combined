# -*- coding: utf-8 -*-
# sim3: screen applied inside every replication; true compounded CAGR; calibrated to the three logs
# (rho~0.7, log-vol dispersion 0.5, null Sharpe-estimate sd ~0.011, premium world with median annual Sharpe ~0.5).
# For the SAME winner (max CAGR among screened set) four benchmarks are compared:
#   A: sd_all*h(N)          (full set)
#   C: sd_all*h(n)          (count effect only)
#   R: sd_rand*h(n)         (random subset of n candidates containing the winner: dispersion of an unscreened n-set)
#   S: sd_S*h(n)            (screened set)  [n=1 -> SR0=0 by convention]
import sys, json, pathlib
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from scipy import stats

WORK = pathlib.Path(r'C:\Users\15624\Desktop\论文修改\_frl_work')
G = 0.5772156649


def h(n):
    return (1 - G) * stats.norm.ppf(1 - 1 / n) + G * stats.norm.ppf(1 - 1 / (n * np.e))


T = 2431; N = 60; ANN = 252.0; VOL = 0.143; VD = 0.5; RHO = 0.7
LAG = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))


def psr_se(x):
    std = x.std(ddof=1); sr = x.mean() / std
    sk = stats.skew(x); ku = stats.kurtosis(x) + 3
    iid = 1 - sk * sr + (ku - 1) / 4 * sr ** 2
    z = (x - x.mean()) / std
    inf = z - 0.5 * sr * (z ** 2 - 1); inf = inf - inf.mean()
    g0 = inf @ inf / T; lr = g0
    for l in range(1, LAG + 1):
        lr += 2 * (1 - l / (LAG + 1.0)) * (inf[l:] @ inf[:-l] / T)
    vr = lr / g0 if lr > 1e-12 else 1.0
    return sr, np.sqrt(max(iid, 1e-9) * vr / (T - 1))


def dsr(sr, se, sr0):
    return stats.norm.cdf((sr - sr0) / se)


# (true mean daily Sharpe s0, true cross-sectional sd tau of daily Sharpe)
SCEN = {'null': (0.0, 0.0), 'premium': (0.0315, 0.0), 'skill_lo': (0.0315, 0.0084),
        'skill_mid': (0.0315, 0.0135), 'skill_hi': (0.0315, 0.0209)}
SCREENS = [('floor', 0.08), ('floor', 0.10), ('floor', 0.12), ('topk', 3), ('topk', 7)]


def run(s0, tau, reps, rng):
    acc = {sc: dict(n=[], n0=0, n1=0, v=0, r=[], dl=[], pA=0, pC=0, pR=0, pS=0, bad=0, pS1=0, pD=0, pA1=0) for sc in SCREENS}
    for _ in range(reps):
        f = rng.standard_normal((T, 1)); e = rng.standard_normal((T, N))
        sig = (VOL / np.sqrt(ANN)) * np.exp(VD * rng.standard_normal(N) - VD ** 2 / 2)
        S = s0 + tau * rng.standard_normal(N)
        X = sig * (S + np.sqrt(RHO) * f + np.sqrt(1 - RHO) * e)
        cagr = np.exp(np.log1p(X).sum(axis=0) * ANN / T) - 1
        SRv = X.mean(axis=0) / X.std(axis=0, ddof=1)
        sd_all = SRv.std(ddof=1); sr0A = sd_all * h(N)
        cache = {}

        def pse(i):
            if i not in cache: cache[i] = psr_se(X[:, i])
            return cache[i]
        order = np.argsort(-cagr)
        for sc in SCREENS:
            a = acc[sc]
            if sc[0] == 'floor': Sset = np.where(cagr > sc[1])[0]
            else: Sset = order[:sc[1]]
            n = len(Sset); a['n'].append(n)
            if n == 0: a['n0'] += 1; continue
            w = Sset[np.argmax(cagr[Sset])]
            sr, se = pse(w)
            if n == 1:
                a['n1'] += 1; a['pS1'] += dsr(sr, se, 0.0) > 0.95; a['pA1'] += dsr(sr, se, sr0A) > 0.95; continue  # v3m: pass_all_n1 (no RNG)
            sdS = SRv[Sset].std(ddof=1)
            others = np.setdiff1d(np.arange(N), [w])
            Rr = np.concatenate([[w], rng.choice(others, n - 1, replace=False)])
            sdR = SRv[Rr].std(ddof=1)
            dA = dsr(sr, se, sr0A); dC = dsr(sr, se, sd_all * h(n)); dR = dsr(sr, se, sdR * h(n)); dS = dsr(sr, se, sdS * h(n))
            a['v'] += 1; a['r'].append(sdS / sd_all); a['dl'].append(dS - dA)
            a['pA'] += dA > 0.95; a['pC'] += dC > 0.95; a['pR'] += dR > 0.95; a['pS'] += dS > 0.95
            a['pD'] += dsr(sr, se, sdS * h(N)) > 0.95  # v3m: pass_disp_only, N=60 kept, qualified-set sd (no RNG)
            a['bad'] += (S[w] < np.median(S)) if tau > 0 else 0
    out = {}
    for sc, a in acc.items():
        v = max(a['v'], 1); ns = np.array(a['n'])
        se = lambda p: float(np.sqrt(max(p * (1 - p), 0) / v))
        out['%s%.2f' % sc] = dict(reps=reps, valid_n_ge2=a['v'], p_n0=a['n0'] / reps, p_n1=a['n1'] / reps, n_mean=float(ns.mean()), n_median=float(np.median(ns)),
            r_mean=float(np.mean(a['r'])) if a['r'] else None, delta_mean=float(np.mean(a['dl'])) if a['dl'] else None,
            pass_all=a['pA'] / v, pass_count_only=a['pC'] / v, pass_rand_subset=a['pR'] / v, pass_screened=a['pS'] / v,
            se_pass_screened=se(a['pS'] / v), se_pass_all=se(a['pA'] / v),
            pass_n1_psr0=(a['pS1'] / a['n1']) if a['n1'] else None, winner_below_median_true_sr=a['bad'] / v,
            pass_disp_only=a['pD'] / v, pass_all_n1=(a['pA1'] / a['n1']) if a['n1'] else None,
            n0_count=int(a['n0']), n1_count=int(a['n1']), cnt_pass_all=int(a['pA']), cnt_pass_count_only=int(a['pC']), cnt_pass_rand_subset=int(a['pR']), cnt_pass_screened=int(a['pS']), cnt_pass_disp_only=int(a['pD']), cnt_pass_n1_psr0=int(a['pS1']), cnt_pass_all_n1=int(a['pA1']))
    return out


REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(20261501)
OUT = {'meta': dict(T=T, N=N, rho=RHO, vd=VD, vol=VOL, reps=REPS, seed=20261501, scen=SCEN)}
for k, (s0, tau) in SCEN.items():
    OUT[k] = run(s0, tau, REPS, rng)
    print('=====', k, flush=True)
    for sk, v in OUT[k].items():
        print(' %-9s n=%.1f valid=%d r=%s dlt=%s | pass all %.3f count %.3f rand %.3f scr %.3f (se %.3f) | n0 %.2f n1 %.2f | bad %.2f' % (
            sk, v['n_mean'], v['valid_n_ge2'], None if v['r_mean'] is None else round(v['r_mean'], 3),
            None if v['delta_mean'] is None else round(v['delta_mean'], 3), v['pass_all'], v['pass_count_only'], v['pass_rand_subset'],
            v['pass_screened'], v['se_pass_screened'], v['p_n0'], v['p_n1'], v['winner_below_median_true_sr']), flush=True)
    json.dump(OUT, open(WORK / 'sim3_out.json', 'w', encoding='utf-8'), indent=1)
print('saved sim3_out.json')
