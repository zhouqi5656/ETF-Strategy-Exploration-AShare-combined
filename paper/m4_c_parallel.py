# -*- coding: utf-8 -*-
# m4_c_parallel: sharded parallel Part C. Imports m4_corrected_dsr (not modified).
# Seeds: rep r of world w -> SeedSequence([20261901, w, r]) (independent of total reps => 500 tier is a prefix of 2000).
# Heavy subsets (200 noise-bootstrap, 300 selection-bootstrap) drawn once from reps 0..499 via SeedSequence([20261901, w, 999]).
# Bootstrap seeds: SeedSequence([20261901, w, r, 1]) noise, ([.., 2]) selection. Smoke tier (reps<500) uses its own subsets/dir.
# usage: launch <reps> <lo> <nproc> | merge <reps> | worker <tag> <world> <kind> <a> <b>
import sys, os, json, pathlib, subprocess, time
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
import numpy as np
WORK = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import m4_corrected_dsr as m

SEED_C = 20261901; NB_NOISE = 300; NB_SEL = 500; N_NOISE = 200; N_SEL = 300; PREFIX = 500
WORLDS = list(m.SCEN); DN = ('full', 'noise', 'noise_keff')
ROOT = WORK / 'outputs' / 'm4_c_shards'


def tag_of(reps): return 'pref' if reps >= PREFIX else 'smoke%d' % reps
def pool(reps): return min(reps, PREFIX)


def subsets(reps, wi):
    r = np.random.default_rng(np.random.SeedSequence([SEED_C, wi, 999]))
    P = pool(reps)
    a = sorted(r.choice(P, min(N_NOISE, P), replace=False).tolist())
    b = sorted(r.choice(P, min(N_SEL, P), replace=False).tolist())
    return a, b


def sseed(*k): return int(np.random.SeedSequence([SEED_C, *k]).generate_state(1)[0])


def gen(wi, r):
    s0, tau = m.SCEN[WORLDS[wi]]; T, N = m.T_S, m.N
    rng = np.random.default_rng(np.random.SeedSequence([SEED_C, wi, r]))
    f = rng.standard_normal((T, 1)); e = rng.standard_normal((T, N))
    sig = (m.VOL / np.sqrt(m.ANN)) * np.exp(m.VD * rng.standard_normal(N) - m.VD ** 2 / 2)
    S = s0 + tau * rng.standard_normal(N)
    return sig * (S + np.sqrt(m.RHO) * f + np.sqrt(1 - m.RHO) * e)


def basics(X):
    T, N = X.shape
    cagr = np.exp(np.log1p(X).sum(axis=0) * m.ANN / T) - 1
    SRv = X.mean(axis=0) / X.std(axis=0, ddof=1); sd_all = SRv.std(ddof=1)
    rb = float(np.corrcoef(X.T)[m.IU].mean()); nz = np.sqrt((1 - rb) / T); ke = m.keff(rb)
    wa = int(np.argmax(cagr)); sr, se = m.psr_se(X[:, wa])
    return cagr, SRv, sd_all, rb, nz, ke, wa, sr, se


def worker(tag, world, kind, a, b):
    if not json.load(open(m.OUTP, encoding='utf-8')).get('A', {}).get('reproduced'):
        print('Part A not reproduced - stop'); sys.exit(2)
    wi = WORLDS.index(world); N = m.N; reps_for_sub = PREFIX if tag == 'pref' else int(tag[5:])
    sn, ss = subsets(reps_for_sub, wi)
    idx = range(a, b) if kind == 'main' else (sn if kind == 'noise' else ss)[a:b]
    rows = []
    for r in idx:
        X = gen(wi, r); cagr, SRv, sd_all, rb, nz, ke, wa, sr, se = basics(X)
        if kind == 'main':
            bm = {'full': sd_all * m.h(N), 'noise': nz * m.h(N), 'noise_keff': nz * m.h(ke)}
            row = dict(r=r, rho=rb, all={d: bool(m.dsr(sr, se, bm[d]) > 0.95) for d in DN}, scr=None)
            Ss = np.where(cagr > 0.12)[0]
            if len(Ss):
                ws = int(Ss[np.argmax(cagr[Ss])]); sr2, se2 = (sr, se) if ws == wa else m.psr_se(X[:, ws])
                row['scr'] = {d: bool(m.dsr(sr2, se2, bm[d]) > 0.95) for d in DN}
        elif kind == 'noise':
            bs = float(m.noise_draws(X, sseed(wi, r, 1), NB_NOISE, 20).mean())
            row = dict(r=r, cf=float(nz), bs=bs,
                       pass_cf=bool(m.dsr(sr, se, nz * m.h(ke)) > 0.95), pass_bs=bool(m.dsr(sr, se, bs * m.h(ke)) > 0.95),
                       pass_cf_noise=bool(m.dsr(sr, se, nz * m.h(N)) > 0.95), pass_bs_noise=bool(m.dsr(sr, se, bs * m.h(N)) > 0.95))
        else:
            Xd = X - X.mean(axis=0); g = np.random.default_rng(sseed(wi, r, 2)); cnt = 0
            for _ in range(NB_SEL):
                Z = Xd[m.stationary_idx(g, m.T_S, 20)]
                cnt += m.sharpe(Z)[np.argmax(np.log1p(Z).sum(axis=0))] >= SRv[wa]
            row = dict(r=r, sel_p=cnt / NB_SEL)
        rows.append(row)
    d = ROOT / tag; d.mkdir(parents=True, exist_ok=True)
    json.dump(dict(world=world, kind=kind, a=a, b=b, rows=rows), open(d / ('%s_%s_%05d_%05d.json' % (kind, world, a, b)), 'w', encoding='utf-8'))
    print('shard done', kind, world, a, b, flush=True)


def launch(reps, lo, nproc, main_chunk=50, heavy_chunk=25):
    nproc = min(nproc, 8); tag = tag_of(reps); d = ROOT / tag; d.mkdir(parents=True, exist_ok=True)
    heavy, main = [], []
    for wi, w in enumerate(WORLDS):
        sn, ss = subsets(reps, wi)
        if lo == 0:
            for kind, L, c in (('sel', len(ss), heavy_chunk), ('noise', len(sn), heavy_chunk)):
                for a in range(0, L, c): heavy.append((kind, w, a, min(a + c, L)))
        for a in range(lo, reps, main_chunk): main.append(('main', w, a, min(a + main_chunk, reps)))
    jobs = [j for j in heavy + main if not (d / ('%s_%s_%05d_%05d.json' % j)).exists()]
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    flags = 0x00004000 if os.name == 'nt' else 0  # BELOW_NORMAL_PRIORITY_CLASS
    run = []; t0 = time.time(); fails = 0; print('jobs', len(jobs), 'nproc', nproc, flush=True)
    while jobs or run:
        while jobs and len(run) < nproc:
            k, w, a, b = jobs.pop(0); lf = open(d / ('%s_%s_%05d_%05d.log' % (k, w, a, b)), 'w', encoding='utf-8')
            cmd = [sys.executable, str(WORK / 'm4_c_parallel.py'), 'worker', tag, w, k, str(a), str(b)]
            run.append((subprocess.Popen(cmd, env=env, cwd=str(WORK), stdout=lf, stderr=subprocess.STDOUT, creationflags=flags), lf, (k, w, a, b)))
        for item in run[:]:
            p, lf, j = item
            if p.poll() is not None:
                lf.close(); run.remove(item); fails += p.returncode != 0
                print('finished', j, 'rc', p.returncode, round(time.time() - t0), 's', flush=True)
        time.sleep(2)
    print('all shards finished, failures:', fails); sys.exit(1 if fails else 0)


def rate(lst):
    n = len(lst); p = float(np.mean(lst)) if n else float('nan')
    return dict(n=n, pass_rate=p, se=float(np.sqrt(p * (1 - p) / n)) if n else None)


def load(tag, kind, w):
    rows = {}
    for fp in sorted((ROOT / tag).glob('%s_%s_*.json' % (kind, w))):
        for x in json.load(open(fp, encoding='utf-8'))['rows']:
            if x['r'] in rows: print('DUPLICATE', kind, w, x['r']); sys.exit(3)
            rows[x['r']] = x
    return rows


def merge(reps):
    tag = tag_of(reps)
    out = dict(meta=dict(reps=reps, prefix_design='rep seed = SeedSequence([20261901, world_idx, rep]); 500 tier = reps 0-499 of 2000 tier',
                         nb_noise=NB_NOISE, nb_sel=NB_SEL, block=20, floor=0.12))
    for wi, w in enumerate(WORLDS):
        M = load(tag, 'main', w); rows = [M[r] for r in range(reps) if r in M]
        if len(rows) != reps: print('MERGE MISMATCH', w, len(rows), 'of', reps); sys.exit(3)
        sn, ss = subsets(reps, wi); NZ = load(tag, 'noise', w); SL = load(tag, 'sel', w)
        if sorted(NZ) != sn or sorted(SL) != ss: print('SUBSAMPLE MISMATCH', w); sys.exit(3)
        res = dict(reps=reps, p_no_survivor=float(np.mean([x['scr'] is None for x in rows])),
                   rates={'all|%s' % k: rate([x['all'][k] for x in rows]) for k in DN})
        res['rates'].update({'scr|%s' % k: rate([x['scr'][k] for x in rows if x['scr'] is not None]) for k in DN})
        cmp = list(NZ.values()); ratio = np.array([c['bs'] / c['cf'] for c in cmp])
        res['noise_closed_vs_boot'] = dict(n=len(cmp), ratio_mean=float(ratio.mean()), ratio_q05=float(np.quantile(ratio, .05)),
            ratio_q95=float(np.quantile(ratio, .95)), share_abs_dev_gt_10pct=float(np.mean(np.abs(ratio - 1) > .10)),
            decision_agree_noise_keff=float(np.mean([c['pass_cf'] == c['pass_bs'] for c in cmp])),
            decision_agree_noise=float(np.mean([c['pass_cf_noise'] == c['pass_bs_noise'] for c in cmp])),
            pass_cf_noise_keff=float(np.mean([c['pass_cf'] for c in cmp])), pass_bs_noise_keff=float(np.mean([c['pass_bs'] for c in cmp])))
        br = np.array([SL[r]['sel_p'] < 0.05 for r in ss]); A = {'boot_reject_rate': rate(br.tolist())}
        for k in DN:
            dp = np.array([M[r]['all'][k] for r in ss])
            A[k] = dict(n=len(ss), both_pass=float(np.mean(dp & br)), both_fail=float(np.mean(~dp & ~br)),
                        dsr_only=float(np.mean(dp & ~br)), boot_only=float(np.mean(~dp & br)), agree=float(np.mean(dp == br)))
        res['agreement_vs_selection_bootstrap'] = A; out[w] = res
        print('=====', w, json.dumps({k: [round(v['pass_rate'], 4), None if v['se'] is None else round(v['se'], 4), v['n']] for k, v in res['rates'].items()}),
              '| bs/cf %.3f | agree nk %.3f | boot rej %.3f' % (res['noise_closed_vs_boot']['ratio_mean'], A['noise_keff']['agree'], A['boot_reject_rate']['pass_rate']), flush=True)
    fp = WORK / 'outputs' / ('m4_c_parallel_reps%d.json' % reps)
    json.dump(out, open(fp, 'w', encoding='utf-8'), indent=1); print('saved', fp)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'worker': worker(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    elif c == 'launch': launch(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif c == 'merge': merge(int(sys.argv[2]))
