# -*- coding: utf-8 -*-
# m2_unified_ratio: referee A M2 - statistic-consistent understatement ratios.
# Same null/draws as calc20 (zero-skill demeaned null, 20-day stationary blocks, NB=20000, seed 20261501).
# sharpe/stationary_idx copied verbatim from calc20.py (calc20 has no main guard; importing it would re-run and overwrite its output).
#  (a) max-Sharpe rule : p(max SR of all 60 >= SR_w) / p(max SR within qualified >= SR_w)
#  (b) CAGR rule       : p(SR of top-CAGR of all 60 >= SR_w) / p(SR of top-CAGR within qualified >= SR_w)
import sys, json, pathlib, time
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd

SEED = 20261501
NB = 20000
BLOCK = 20
root = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(__file__).resolve().parent
T_DIR = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
PUB = {'claude': dict(p_top1_cagr=0.018, p_all_max_sr=0.044, p_fixed_max_sr=0.0051),
       'chatgpt': dict(p_top1_cagr=0.010, p_all_max_sr=0.017, p_fixed_max_sr=0.0031),
       'deepseek': dict(p_top1_cagr=0.117, p_all_max_sr=0.165, p_fixed_max_sr=0.0131)}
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


def se(p):
    return float(np.sqrt(p * (1 - p) / NB))


calc20 = json.load(open(WORK / 'calc20_out.json', encoding='utf-8'))
OUT = {'meta': dict(seed=SEED, NB=NB, block=BLOCK, null='zero-skill, each candidate demeaned',
                    cagr_rank='sum log1p (monotone in CAGR), as calc20')}
repro_ok = True
for name, d in T_DIR.items():
    repo = root / d
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    X = M[list(range(1, 61))].to_numpy(dtype=float); T = X.shape[0]
    rows = [json.loads(l) for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8') if l.strip()]
    qual = sorted(int(str(r['round_id']).lstrip('Rr_')) for r in rows if r.get('hard_constraints_passed'))
    qi = np.array([k - 1 for k in qual]); nq = len(qi)
    SR = sharpe(X); sw = SR[WIN[name] - 1]
    Xd = X - X.mean(axis=0)
    rng = np.random.default_rng(SEED)
    c_fix = c_top1 = c_max = c_qtop = 0
    for i in range(NB):
        idx = stationary_idx(rng, T, BLOCK)
        Zb = Xd[idx]
        cg = np.log1p(Zb).sum(axis=0)
        s = sharpe(Zb)
        c_fix += s[qi].max() >= sw
        c_top1 += s[np.argmax(cg)] >= sw
        c_max += s.max() >= sw
        c_qtop += s[qi[np.argmax(cg[qi])]] >= sw
    p = dict(p_all_max_sr=c_max / NB, p_fixed_max_sr=c_fix / NB,
             p_top1_cagr=c_top1 / NB, p_qual_top_cagr=c_qtop / NB)
    chk = {}
    for k, v in PUB[name].items():
        exact = calc20[name][k]
        tol = 3 * se(v) + 0.5 * 10 ** (-len(str(v).split('.')[1]))
        ok = (v == v) and abs(p[k] - v) <= tol
        chk[k] = dict(ours=p[k], calc20=exact, published=v, identical_to_calc20=bool(p[k] == exact),
                      within_tol_of_published=bool(ok), tol=tol)
        repro_ok &= ok
    o = dict(n_qual=nq, qualified=qual, winner=WIN[name], single_candidate=bool(nq == 1),
             p=p, mc_se={k: se(v) for k, v in p.items()}, reproduction=chk,
             a_max_sharpe=dict(num=p['p_all_max_sr'], den=p['p_fixed_max_sr'],
                               ratio=p['p_all_max_sr'] / p['p_fixed_max_sr']),
             b_cagr_rule=dict(num=p['p_top1_cagr'], den=p['p_qual_top_cagr'],
                              ratio=p['p_top1_cagr'] / p['p_qual_top_cagr']),
             published_mixed_ratio=p['p_top1_cagr'] / p['p_fixed_max_sr'])
    OUT[name] = o
    print(name, json.dumps(o, default=float), round(time.time() - t0), 's', flush=True)

OUT['meta']['reproduction_ok'] = bool(repro_ok)
multi = [n for n in T_DIR if not OUT[n]['single_candidate']]
for key in ('a_max_sharpe', 'b_cagr_rule'):
    r = [OUT[n][key]['ratio'] for n in multi]
    OUT['meta'][key + '_range_multi_candidate_logs'] = dict(logs=multi, min=min(r), max=max(r))
(WORK / 'outputs').mkdir(exist_ok=True)
json.dump(OUT, open(WORK / 'outputs' / 'm2_unified_ratio_out.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=float)
print('reproduction_ok', repro_ok)
print('saved outputs/m2_unified_ratio_out.json')
if not repro_ok:
    sys.exit('REPRODUCTION FAILED - do not use ratios')
