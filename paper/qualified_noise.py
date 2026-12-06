"""Stationary bootstrap for the qualified-set dispersion in Appendix B.3."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from m4_corrected_dsr import noise_draws, sharpe


paper = Path(__file__).resolve().parent
members = {'claude': (56, 58, 59), 'chatgpt': (46, 55, 56, 57, 58, 59, 60), 'deepseek': (45,)}
result = {'seed': 20261601, 'draws': 4000, 'mean_block': 20, 'logs': {}}
for model, qualified in members.items():
    entry = {'qualified_rounds': qualified}
    result['logs'][model] = entry
    if len(qualified) < 2:
        continue
    rel = 'outputs/cscv_pbo_60/common_daily_net_returns.csv'
    matrix = pd.read_csv(paper.parent / model / rel, index_col=0)
    matrix.columns = [int(c.lstrip('Rr')) for c in matrix.columns]
    x = matrix[list(qualified)].to_numpy()
    obs = float(sharpe(x).std(ddof=1))
    draws = noise_draws(x, result['seed'], result['draws'], result['mean_block'])
    entry.update(observed_sd=obs, noise_mean=float(draws.mean()),
                 observed_to_noise=float(obs / draws.mean()), percentile=float(100 * np.mean(draws <= obs)))
out = paper / 'outputs/qualified_noise.json'
out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(out)
