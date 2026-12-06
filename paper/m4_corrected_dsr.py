# -*- coding: utf-8 -*-
# m4_corrected_dsr: practical value of the corrected full-set DSR (noise dispersion + K_eff), Section 4.4 / Table 2.
# usage: python m4_corrected_dsr.py A
#        python m4_corrected_dsr.py B
#        python m4_corrected_dsr.py C <reps> [world1,world2,...]
# Read-only use of calc21.py / sim3.py / calc15.py / prepare.py. The sim3 DGP is copied verbatim (importing sim3 would run it).
import sys, json, pathlib, importlib.util, os, time
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats

root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
OUTP = WORK / 'outputs' / 'm4_corrected_dsr_out.json'
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
G = 0.5772156649
SEED = 20261601          # calc21 seed (part A must reproduce with it)
SEED_C = 20261901
TARGET = {'claude': (0.96523, 0.94138), 'chatgpt': (0.98065, 0.96641), 'deepseek': (0.85823, 0.79396)}  # (noise+keff, noise only)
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


def noise_draws(X, seed, B, blk):
    rng = np.random.default_rng(seed); T = X.shape[0]; Xd = X - X.mean(axis=0)
    return np.array([np.std(sharpe(Xd[stationary_idx(rng, T, blk)]), ddof=1) for _ in range(B)])


def corr_stats(X):
    C = np.corrcoef(X.T); u = C[np.triu_indices(X.shape[1], 1)]
    return float(u.mean()), float(np.median(u))


def keff(r, n=60):
    return r + (1 - r) * n


def save(key, val):
    D = json.load(open(OUTP, encoding='utf-8')) if OUTP.exists() else {}
    D[key] = val
    OUTP.parent.mkdir(exist_ok=True)
    json.dump(D, open(OUTP, 'w', encoding='utf-8'), indent=1, default=float)


def require_A():
    D = json.load(open(OUTP, encoding='utf-8')) if OUTP.exists() else {}
    if not D.get('A', {}).get('reproduced'):
        print('Part A not reproduced - refusing to run B/C'); sys.exit(2)


def load_log(name):
    repo = root / name; os.chdir(repo)
    spec = importlib.util.spec_from_file_location('m4_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['m4_' + name] = mod; spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float)
    return mod, X


# ---------------- A: reproduction ----------------
def partA():
    res = {}; ok = True
    for name in WIN:
        mod, X = load_log(name); rw = X[:, WIN[name] - 1]
        nd = noise_draws(X, SEED, 4000, 20); m = float(nd.mean()); rb, _ = corr_stats(X)
        dk = float(mod.calc_psr(rw, sr_benchmark=m * h(keff(rb))))
        dn = float(mod.calc_psr(rw, sr_benchmark=m * h(60)))
        dif = max(abs(dk - TARGET[name][0]), abs(dn - TARGET[name][1])); ok = ok and dif <= 1e-3
        res[name] = dict(noise_sd_mean=m, rho_bar=rb, K_eff=keff(rb), dsr_noise_keff=dk, dsr_noise=dn,
                         target_noise_keff=TARGET[name][0], target_noise=TARGET[name][1], max_abs_diff=dif)
        print(name, 'noise_keff %.5f (target %.5f)  noise %.5f (target %.5f)  maxdiff %.2e' % (dk, TARGET[name][0], dn, TARGET[name][1], dif), round(time.time() - t0), 's', flush=True)
    res['reproduced'] = bool(ok); save('A', res)
    print('REPRODUCED' if ok else 'REPRODUCTION FAILED - stop')
    if not ok: sys.exit(2)


# ---------------- B: sensitivity on real logs ----------------
def partB():
    require_A(); out = {}
    for name in WIN:
        mod, X = load_log(name); rw = X[:, WIN[name] - 1]; rb, rm = corr_stats(X)
        psr = lambda c, hac: float(mod.calc_psr(rw, sr_benchmark=float(c), hac_max_lag=hac))
        grid = []
        for blk in (5, 20, 60):
            nd = noise_draws(X, SEED, 4000, blk)
            for st, v in (('mean', float(nd.mean())), ('median', float(np.median(nd)))):
                for kn, n in (('rho_bar', keff(rb)), ('rho_median', keff(rm)), ('none', 60.0)):
                    for hn, hac in (('hac_auto', None), ('hac_off', 0)):
                        d = psr(v * h(n), hac)
                        grid.append(dict(block=blk, stat=st, keff=kn, hac=hn, noise_sd=v, n_eff=float(n), dsr=d, passed=bool(d > 0.95)))
        dims = ('block', 'stat', 'keff', 'hac')
        base = next(g for g in grid if g['block'] == 20 and g['stat'] == 'mean' and g['keff'] == 'rho_bar' and g['hac'] == 'hac_auto')
        flips = [g for g in grid if g['passed'] != base['passed']]
        single = [g for g in flips if sum(g[k] != base[k] for k in dims) == 1]
        mc = {}
        for B in (1000, 4000, 16000):
            ds = [psr(noise_draws(X, SEED + 1000 + s, B, 20).mean() * h(keff(rb)), None) for s in range(10)]
            mc[str(B)] = dict(min=min(ds), max=max(ds), mean=float(np.mean(ds)), sd=float(np.std(ds, ddof=1)), n_pass_of_10=int(sum(d > 0.95 for d in ds)), dsr=ds)
            print(' ', name, 'B=%d DSR range [%.4f, %.4f] pass %d/10' % (B, min(ds), max(ds), mc[str(B)]['n_pass_of_10']), round(time.time() - t0), 's', flush=True)
        out[name] = dict(rho_bar=rb, rho_median=rm, K_eff_bar=keff(rb), K_eff_median=keff(rm), baseline=base, n_variants=len(grid),
                         n_pass=int(sum(g['passed'] for g in grid)), dsr_min=min(g['dsr'] for g in grid), dsr_max=max(g['dsr'] for g in grid),
                         stable=len(flips) == 0, flips=flips, single_change_flips=single, grid=grid, mc=mc)
        print(name, 'base %.4f pass=%s | variants pass %d/%d | DSR [%.4f, %.4f] | single-change flips: %s' % (
            base['dsr'], base['passed'], out[name]['n_pass'], len(grid), out[name]['dsr_min'], out[name]['dsr_max'],
            [{k: g[k] for k in dims} for g in single]), flush=True)
    save('B', out)


# ---------------- C: size / power (sim3 DGP, copied) ----------------
T_S = 2431; N = 60; ANN = 252.0; VOL = 0.143; VD = 0.5; RHO = 0.7
LAG = int(np.floor(4.0 * (T_S / 100.0) ** (2.0 / 9.0)))
SCEN = {'null': (0.0, 0.0), 'premium': (0.0315, 0.0), 'skill_lo': (0.0315, 0.0084),
        'skill_mid': (0.0315, 0.0135), 'skill_hi': (0.0315, 0.0209)}
IU = np.triu_indices(N, 1)


def psr_se(x):  # verbatim from sim3
    std = x.std(ddof=1); sr = x.mean() / std
    sk = stats.skew(x); ku = stats.kurtosis(x) + 3
    iid = 1 - sk * sr + (ku - 1) / 4 * sr ** 2
    z = (x - x.mean()) / std
    inf = z - 0.5 * sr * (z ** 2 - 1); inf = inf - inf.mean()
    g0 = inf @ inf / T_S; lr = g0
    for l in range(1, LAG + 1):
        lr += 2 * (1 - l / (LAG + 1.0)) * (inf[l:] @ inf[:-l] / T_S)
    vr = lr / g0 if lr > 1e-12 else 1.0
    return sr, np.sqrt(max(iid, 1e-9) * vr / (T_S - 1))


def dsr(sr, se, sr0):
    return float(stats.norm.cdf((sr - sr0) / se))


def rate(lst):
    n = len(lst); p = float(np.mean(lst)) if n else float('nan')
    return dict(n=n, pass_rate=p, se=float(np.sqrt(p * (1 - p) / n)) if n else None)


def partC(reps, worlds, nb_noise=300, nb_sel=500):
    require_A()
    D = json.load(open(OUTP, encoding='utf-8')) if OUTP.exists() else {}
    key = 'C_reps%d' % reps; res = D.get(key, {'meta': dict(reps=reps, nb_noise=nb_noise, nb_sel=nb_sel, n_sub_noise=200, n_sub_sel=300, seed=SEED_C, block=20, floor=0.12)})
    DN = ('full', 'noise', 'noise_keff')
    for k in worlds:
        s0, tau = SCEN[k]; rng = np.random.default_rng(SEED_C + list(SCEN).index(k))
        sub_noise = set(rng.choice(reps, min(200, reps), replace=False).tolist())
        sub_sel = set(rng.choice(reps, min(300, reps), replace=False).tolist())
        P = {(w, d): [] for w in ('all', 'scr') for d in DN}; n0 = 0; cmp = []; agr = []
        for r in range(reps):
            f = rng.standard_normal((T_S, 1)); e = rng.standard_normal((T_S, N))
            sig = (VOL / np.sqrt(ANN)) * np.exp(VD * rng.standard_normal(N) - VD ** 2 / 2)
            S = s0 + tau * rng.standard_normal(N)
            X = sig * (S + np.sqrt(RHO) * f + np.sqrt(1 - RHO) * e)
            cagr = np.exp(np.log1p(X).sum(axis=0) * ANN / T_S) - 1
            SRv = X.mean(axis=0) / X.std(axis=0, ddof=1); sd_all = SRv.std(ddof=1)
            rb = float(np.corrcoef(X.T)[IU].mean()); nz = np.sqrt((1 - rb) / T_S); ke = keff(rb)
            bm = {'full': sd_all * h(N), 'noise': nz * h(N), 'noise_keff': nz * h(ke)}
            wa = int(np.argmax(cagr)); sr, se = psr_se(X[:, wa])
            for d in DN: P[('all', d)].append(dsr(sr, se, bm[d]) > 0.95)
            Sset = np.where(cagr > 0.12)[0]
            if len(Sset) == 0: n0 += 1
            else:
                ws = int(Sset[np.argmax(cagr[Sset])]); sr2, se2 = (sr, se) if ws == wa else psr_se(X[:, ws])
                for d in DN: P[('scr', d)].append(dsr(sr2, se2, bm[d]) > 0.95)
            if r in sub_noise:
                bs = float(noise_draws(X, int(rng.integers(1 << 31)), nb_noise, 20).mean())
                cmp.append(dict(cf=float(nz), bs=bs, pass_cf=bool(dsr(sr, se, nz * h(ke)) > 0.95), pass_bs=bool(dsr(sr, se, bs * h(ke)) > 0.95),
                                pass_cf_noise=bool(dsr(sr, se, nz * h(N)) > 0.95), pass_bs_noise=bool(dsr(sr, se, bs * h(N)) > 0.95)))
            if r in sub_sel:
                Xd = X - X.mean(axis=0); rb2 = np.random.default_rng(int(rng.integers(1 << 31))); cnt = 0
                for _ in range(nb_sel):
                    Z = Xd[stationary_idx(rb2, T_S, 20)]
                    cnt += sharpe(Z)[np.argmax(np.log1p(Z).sum(axis=0))] >= SRv[wa]
                p = cnt / nb_sel
                agr.append(dict(p=float(p), boot_reject=bool(p < 0.05), **{d: bool(P[('all', d)][-1]) for d in DN}))
            if (r + 1) % 250 == 0: print('  ', k, r + 1, round(time.time() - t0), 's', flush=True)
        ratio = np.array([c['bs'] / c['cf'] for c in cmp])
        noise_cmp = dict(n=len(cmp), ratio_mean=float(ratio.mean()), ratio_q05=float(np.quantile(ratio, .05)), ratio_q95=float(np.quantile(ratio, .95)),
                         share_abs_dev_gt_10pct=float(np.mean(np.abs(ratio - 1) > 0.10)),
                         corr=float(np.corrcoef([c['cf'] for c in cmp], [c['bs'] for c in cmp])[0, 1]),
                         decision_agree_noise_keff=float(np.mean([c['pass_cf'] == c['pass_bs'] for c in cmp])),
                         decision_agree_noise=float(np.mean([c['pass_cf_noise'] == c['pass_bs_noise'] for c in cmp])),
                         pass_rate_cf_noise_keff=float(np.mean([c['pass_cf'] for c in cmp])), pass_rate_bs_noise_keff=float(np.mean([c['pass_bs'] for c in cmp])))
        A = {}
        br = np.array([a['boot_reject'] for a in agr])
        for d in DN:
            dp = np.array([a[d] for a in agr])
            A[d] = dict(n=len(agr), both_pass=float(np.mean(dp & br)), both_fail=float(np.mean(~dp & ~br)), dsr_only=float(np.mean(dp & ~br)),
                        boot_only=float(np.mean(~dp & br)), agree=float(np.mean(dp == br)))
        A['boot_reject_rate'] = rate(br.tolist())
        res[k] = dict(reps=reps, p_no_survivor=n0 / reps,
                      rates={'%s|%s' % (w, d): rate(P[(w, d)]) for w in ('all', 'scr') for d in DN},
                      noise_closed_vs_boot=noise_cmp, agreement_vs_selection_bootstrap=A)
        print('=====', k, json.dumps({kk: round(v['pass_rate'], 4) for kk, v in res[k]['rates'].items()}), '| ratio bs/cf %.3f agree(noise_keff) %.3f' % (
            noise_cmp['ratio_mean'], A['noise_keff']['agree']), round(time.time() - t0), 's', flush=True)
        save(key, res)


if __name__ == '__main__':
    part = sys.argv[1].upper() if len(sys.argv) > 1 else 'A'
    if part == 'A': partA()
    elif part == 'B': partB()
    elif part == 'C':
        reps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
        worlds = sys.argv[3].split(',') if len(sys.argv) > 3 else list(SCEN)
        partC(reps, worlds)
    print('done', round(time.time() - t0), 's')
