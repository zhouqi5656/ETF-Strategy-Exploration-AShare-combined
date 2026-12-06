# -*- coding: utf-8 -*-
# calc12: empirical calibration of the 60 common daily net-return columns (rho, vol dispersion, CAGR / MaxDD distribution, rank disagreement)
import sys, json, pathlib
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats
root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
ANN = 252.0
OUT = {}
for name, d in T_DIR.items():
    M = pd.read_csv(root / d / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    X = M.to_numpy(dtype=float); T, K = X.shape
    mu = X.mean(axis=0); sd = X.std(axis=0, ddof=1)
    SR = mu / sd
    cum = np.cumprod(1 + X, axis=0)
    cagr = cum[-1] ** (ANN / T) - 1
    peak = np.maximum.accumulate(np.vstack([np.ones((1, K)), cum]), axis=0)[1:]
    mdd = (cum / peak - 1).min(axis=0)
    C = np.corrcoef(X.T); iu = np.triu_indices(K, 1)
    cc = C[iu]
    ev = np.linalg.eigvalsh(C)[::-1]
    keff_pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    w = WIN[name] - 1
    rk_cagr = int((cagr > cagr[w]).sum() + 1)
    rk_sr = int((SR > SR[w]).sum() + 1)
    lv = np.log(sd)
    o = dict(T=T, K=K,
        rho_mean=float(cc.mean()), rho_median=float(np.median(cc)), rho_q10=float(np.quantile(cc, .1)), rho_q90=float(np.quantile(cc, .9)),
        pr_keff=keff_pr, top_eig_share=float(ev[0] / K),
        vol_ann_mean=float(sd.mean() * np.sqrt(ANN)), vol_ann_min=float(sd.min() * np.sqrt(ANN)), vol_ann_max=float(sd.max() * np.sqrt(ANN)),
        logvol_sd=float(lv.std(ddof=1)),
        cagr_q=[float(np.quantile(cagr, q)) for q in (0, .1, .25, .5, .75, .9, 1)],
        mdd_q=[float(np.quantile(mdd, q)) for q in (0, .1, .25, .5, .75, .9, 1)],
        sr_ann_q=[float(np.quantile(SR * np.sqrt(ANN), q)) for q in (0, .1, .5, .9, 1)],
        sd_SR_daily=float(SR.std(ddof=1)),
        corr_cagr_vol=float(np.corrcoef(cagr, sd)[0, 1]), corr_cagr_sr=float(np.corrcoef(cagr, SR)[0, 1]),
        spearman_cagr_sr=float(stats.spearmanr(cagr, SR)[0]),
        n_cagr_gt={str(t): int((cagr > t).sum()) for t in (0.12, 0.15, 0.18, 0.20, 0.25, 0.30)},
        n_mdd_ok=int((mdd >= -0.45).sum()),
        winner=dict(col=int(w + 1), cagr=float(cagr[w]), mdd=float(mdd[w]), sr_ann=float(SR[w] * np.sqrt(ANN)), vol_ann=float(sd[w] * np.sqrt(ANN)), rank_cagr=rk_cagr, rank_sharpe=rk_sr))
    # winner defined as the CAGR max among those above floor f -> n and sd_S(Sharpe) for a floor scan
    scan = {}
    for f in (0.0, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35):
        S = np.where(cagr > f)[0]
        if len(S) >= 2:
            scan['%.2f' % f] = dict(n=int(len(S)), sd_S=float(SR[S].std(ddof=1)), r=float(SR[S].std(ddof=1) / SR.std(ddof=1)), winner_col=int(S[np.argmax(cagr[S])] + 1))
        else:
            scan['%.2f' % f] = dict(n=int(len(S)))
    o['floor_scan'] = scan
    OUT[name] = o
    print('=====', name, flush=True)
    print(json.dumps({k: v for k, v in o.items() if k != 'floor_scan'}, ensure_ascii=False), flush=True)
    print(' floor_scan', json.dumps(scan), flush=True)
json.dump(OUT, open(WORK / 'calc12_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('saved calc12_out.json')
