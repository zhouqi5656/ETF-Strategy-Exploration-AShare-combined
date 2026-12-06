"""Print the five rows of Table 3 from the original holdout output records."""
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
models = ('claude', 'chatgpt', 'deepseek')
labels = ('Claude Sonnet 5.5', 'GPT-5.6 Sol', 'DeepSeek V4.1 Flash')
results = [json.loads((ROOT/model/'runs/oos_validation.json').read_text(encoding='utf-8')) for model in models]
assert all(d['trading_days'] == 359 and d['oos_period'] == '2025-01-01 ~ 2026-06-30' for d in results)
rows = [('Series', 'CAGR', 'Sharpe (annualized)', 'Max drawdown', 'PSR (HAC)')]
for index, prefix in (('CSI All Share (price)', 'csi_all_share_'), ('CSI 300 (price)', 'benchmark_')):
    keys = [prefix + k for k in ('ann_return', 'sharpe', 'max_drawdown')]
    x = [[result['metrics'][k] for k in keys] for result in results]
    assert all(values == x[0] for values in x[1:])
    cagr, sharpe, drawdown = x[0]
    rows.append((index, f'{cagr:.2%}', f'{sharpe:.3f}', f'{drawdown:.2%}', ''))
for label, result in zip(labels, results, strict=True):
    m = result['metrics']
    rows.append((f"{label} R{result['winner_round']}", f"{m['ann_return']:.2%}", f"{m['sharpe']:.3f}",
                 f"{m['max_drawdown']:.2%}", f"{m['psr']:.3f}"))
csv.writer(sys.stdout, lineterminator='\n').writerows(rows)
