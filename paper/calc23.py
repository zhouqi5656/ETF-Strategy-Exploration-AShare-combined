# -*- coding: utf-8 -*-
import sys, json, pathlib, itertools
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
root = pathlib.Path(__file__).resolve().parent.parent
repo = root / 'claude'
def sim(a, b):
    ta, tb = set(a.split()), set(b.split())
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0
code = {}
for k in range(1, 61):
    p = repo / 'runs' / 'snapshots' / ('round_%d_train.py' % k)
    if p.exists(): code[k] = p.read_text(encoding='utf-8', errors='ignore')
chain = [54, 56, 58, 59]
pairs = {'%d-%d' % (a, b): sim(code[a], code[b]) for a, b in itertools.combinations(chain, 2)}
cons = [pairs['54-56'], pairs['56-58'], pairs['58-59']]
others = [k for k in code if k not in chain]
nonc = [sim(code[a], code[b]) for a, b in itertools.combinations(others, 2)]
cross = [sim(code[a], code[b]) for a in chain for b in others]
mx = {k: max(sim(code[k], code[o]) for o in others) for k in chain}
near = {}
for k in chain:
    prev = [o for o in code if o < k]
    best = max(prev, key=lambda o: sim(code[k], code[o]))
    near[k] = (best, round(sim(code[k], code[best]), 3))
res = dict(pairs=pairs, chain_mean=float(np.mean(list(pairs.values()))), consecutive_mean=float(np.mean(cons)), nonchain_pairs_mean=float(np.mean(nonc)), nonchain_pairs_median=float(np.median(nonc)), cross_mean=float(np.mean(cross)), max_sim_to_nonchain=mx, nearest_earlier=near, n_nonchain=len(others))
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(pathlib.Path(__file__).resolve().parent / 'calc23_out.json', 'w', encoding='utf-8'), indent=1, default=float)