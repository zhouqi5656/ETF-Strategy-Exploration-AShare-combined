# -*- coding: utf-8 -*-
# calc3: 补算 (1) 工作记忆子集 k/分散/DSR  (2) 2% 无风险利率口径 DSR  (3) 聚类法有效试验数 K_eff(近似 ONC)
import sys, json, pathlib, importlib.util, os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

root = pathlib.Path(__file__).resolve().parent.parent
out_dir = pathlib.Path(__file__).resolve().parent / 'calc3_out'
out_dir.mkdir(exist_ok=True)
T = {'claude': 'claude', 'chatgpt': 'chatgpt', 'deepseek': 'deepseek'}
WIN = {'claude': 59, 'chatgpt': 58, 'deepseek': 45}
G = 0.5772156649
RF = 0.02 / 252


def h(n):
    return (1 - G) * stats.norm.ppf(1 - 1 / n) + G * stats.norm.ppf(1 - 1 / (n * np.e))


def silhouette(D, labels):
    n = len(labels); s = np.zeros(n)
    for i in range(n):
        same = (labels == labels[i]); same[i] = False
        if same.sum() == 0:
            s[i] = 0; continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


R = {}
for name, d in T.items():
    repo = root / d
    os.chdir(repo)
    spec = importlib.util.spec_from_file_location('prep3_' + name, repo / 'prepare.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules['prep3_' + name] = mod
    spec.loader.exec_module(mod)
    M = pd.read_csv(repo / 'outputs' / 'cscv_pbo_60' / 'common_daily_net_returns.csv', index_col=0)
    M.columns = [int(c[1:]) for c in M.columns]
    rows = [json.loads(l) for l in open(repo / 'runs' / 'runs.jsonl', encoding='utf-8') if l.strip()]
    qual = sorted(r['round_id'] for r in rows if r.get('hard_constraints_passed'))
    w = WIN[name]
    allk = list(range(1, 61))

    def sr_vec(Mx):
        return np.array([Mx[k].mean() / (Mx[k].std(ddof=1) + 1e-10) for k in allk])

    def dsr_of(Mx, cand, ks, SRv):
        n = len(ks)
        if n < 2:
            return float(mod.calc_psr(Mx[cand].to_numpy(), sr_benchmark=0.0))
        s0 = float(np.std(SRv[[k - 1 for k in ks]], ddof=1) * h(n))
        return float(mod.calc_psr(Mx[cand].to_numpy(), sr_benchmark=s0))

    out = dict(winner=w, qual=qual)
    # (1) 工作记忆子集: 截至获胜轮已完成的合格候选中, 按 PSR(基准0) 取前 5
    SR0 = sr_vec(M)
    psr_k = {k: float(mod.calc_psr(M[k].to_numpy(), sr_benchmark=0.0)) for k in allk}
    pool = sorted([k for k in qual if k <= w], key=lambda k: -psr_k[k])[:5]
    out['working_memory'] = dict(pool=pool, winner_in_pool=bool(w in pool), k=len(pool),
                                 sd=float(np.std(SR0[[k - 1 for k in pool]], ddof=1)) if len(pool) > 1 else None,
                                 sd_all=float(np.std(SR0, ddof=1)),
                                 dsr=dsr_of(M, w, pool if w in pool else pool + [w], SR0))
    # (2) 2% 无风险口径: 所有候选日收益减去 rf/252, 重算
    Mf = M - RF
    SRf = sr_vec(Mf)
    sd_allf = float(np.std(SRf, ddof=1))
    out['rf2'] = dict(sd_all=sd_allf,
                      dsr_full=dsr_of(Mf, w, allk, SRf),
                      dsr_qual=dsr_of(Mf, w, qual, SRf) if len(qual) > 1 else None,
                      psr_win=float(mod.calc_psr(Mf[w].to_numpy(), sr_benchmark=0.0)),
                      dsr_full_rf0=dsr_of(M, w, allk, SR0),
                      dsr_qual_rf0=dsr_of(M, w, qual, SR0) if len(qual) > 1 else None)
    if name == 'chatgpt':
        out['rf2']['R11_full_rf0'] = dsr_of(M, 11, allk, SR0)
        out['rf2']['R11_full_rf2'] = dsr_of(Mf, 11, allk, SRf)
    # (3) 聚类法有效试验数(平均连接层次聚类 + 轮廓系数, 近似 Lopez de Prado-Lewis ONC)
    C = M.corr().to_numpy()
    D = np.sqrt(np.clip(0.5 * (1 - C), 0, None))
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), 'average')
    best = None
    for kk in range(2, 21):
        lab = fcluster(Z, kk, 'maxclust')
        if len(set(lab)) < 2:
            continue
        sc = silhouette(D, lab)
        if best is None or sc > best[1]:
            best = (kk, sc, lab)
    kk, sc, lab = best
    cl_sr = np.array([SR0[[i for i in range(60) if lab[i] == c]].mean() for c in sorted(set(lab))])
    sd_cl = float(np.std(cl_sr, ddof=1))
    out['cluster'] = dict(K=int(kk), silhouette=sc, sizes=[int((lab == c).sum()) for c in sorted(set(lab))],
                          winner_cluster_size=int((lab == lab[w - 1]).sum()), sd_cluster_mean_sr=sd_cl,
                          dsr_cluster=float(mod.calc_psr(M[w].to_numpy(), sr_benchmark=sd_cl * h(kk))))
    R[name] = out
    print('=====', name)
    print(json.dumps(out, ensure_ascii=False, default=float))

json.dump(R, open(out_dir / 'calc3_results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
print('saved')
