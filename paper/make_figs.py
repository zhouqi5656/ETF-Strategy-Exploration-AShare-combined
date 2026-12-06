# -*- coding: utf-8 -*-
# make_figs: Fig. 1 (dispersion ratio vs n with critical boundary) and Fig. 2 (DSR distribution across disclosure sets)
import sys, json, pathlib
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

W = pathlib.Path(__file__).resolve().parent
OUT = W / 'manuscript'; OUT.mkdir(exist_ok=True)
R = json.load(open(W / 'calc2_out' / 'calc2_results.json', encoding='utf-8'))
C14 = json.load(open(W / 'calc14_out.json', encoding='utf-8'))
LOGS = [('claude', 'Claude Sonnet 5.5', 'o', '#1f4e79'), ('chatgpt', 'GPT-5.6 Sol', 's', '#c55a11'), ('deepseek', 'DeepSeek V4.1 Flash', '^', '#548235')]
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

# ---- Fig 1
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ns = np.arange(2, 61)
for name, lab, mk, col in LOGS:
    crit = np.array([R[name]['crit_true'][str(n)] for n in ns])
    ax.plot(ns, crit, color=col, lw=1.4, ls='-', label=lab + ': boundary')
    sc = C14[name]['floor_scan_repo_cagr']
    pts = [(v['n'], v['ratio']) for f, v in sc.items() if v.get('winner_in') and v.get('ratio') is not None]
    pts.sort()
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=0.8, ls=':', marker=mk, mfc='white', ms=5)
    q = R[name]['qual_vs_lb']
    if q:
        ax.plot([q['n']], [q['ratio_point']], marker=mk, color=col, ms=9, ls='none')
    ax.plot([60], [1.0], marker=mk, color=col, ms=9, mfc='white', mew=1.6, ls='none')
ax.set_xscale('log'); ax.set_xticks([2, 3, 5, 7, 10, 20, 30, 60]); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_ylim(0, 2.0); ax.set_xlabel('Set size n (log scale)'); ax.set_ylabel(r'Dispersion ratio  $sd_S/sd_{all}$')
ax.axhline(1.0, color='grey', lw=0.5)
ax.text(11, 1.3, 'Set sizes below a curve: winner DSR > 0.95\n(boundary shown for each log)', fontsize=7.5, color='dimgrey', va='bottom')
h, l = ax.get_legend_handles_labels()
ax.legend(h, l, frameon=False, fontsize=8, loc='upper right')
ax.text(8.5, 0.02, 'Filled: qualified set.  Open at n = 60: full set.\nDotted: CAGR floors of 0, 3, 6, 8, 10, 12, 14%.', fontsize=7.5, color='dimgrey')
fig.tight_layout(); fig.savefig(OUT / 'fig1.png', dpi=300); plt.close(fig)

# ---- Fig 2
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
for ax, (name, lab, mk, col) in zip(axs, LOGS):
    w = pd.read_csv(W / 'calc2_out' / f'{name}_windows.csv'); w = w[w['n'] >= 2]
    t = pd.read_csv(W / 'calc2_out' / f'{name}_topk.csv')
    r = pd.read_csv(W / 'calc2_out' / f'{name}_random.csv')
    ax.scatter(w['n'], w['dsr'], s=4, color='#bbbbbb', label='contiguous windows', zorder=1)
    g = r.groupby('n')['dsr']
    ax.fill_between(g.median().index, g.quantile(0.05), g.quantile(0.95), color=col, alpha=0.15, lw=0, label='random subsets 5-95%')
    ax.plot(g.median().index, g.median().values, color=col, lw=0.8, label='random subsets median')
    for rule, ls, lb in (('cagr', '-', 'top-k by CAGR'), ('sharpe', '--', 'top-k by Sharpe')):
        tt = t[t['rule'] == rule]
        ax.plot(tt['k'], tt['dsr'], color='k', lw=1.1, ls=ls, label=lb)
    ax.axhline(0.95, color='red', lw=0.8, ls='--')
    ax.set_title(lab, fontsize=9); ax.set_xlabel('Set size n'); ax.set_xlim(1, 61); ax.set_ylim(0, 1.02)
axs[0].set_ylabel('Winner DSR'); axs[0].legend(frameon=False, fontsize=6.5, loc='lower left')
fig.tight_layout(); fig.savefig(OUT / 'fig2.png', dpi=300); plt.close(fig)
print('figs saved', OUT)
