# Disclosure-Set Dependence in the Deflated Sharpe Ratio

Replication materials for *Disclosure-Set Dependence in the Deflated Sharpe Ratio: Evidence from LLM-Agent Strategy Searches*, by Qi Zhou, Jiahui Yan, and Yarong Wang.

## Data and code

The `claude`, `chatgpt`, and `deepseek` directories correspond to Claude Sonnet 5.5, GPT-5.6 Sol, and DeepSeek V4.1 Flash. Each directory contains the following materials.

- `outputs/cscv_pbo_60/common_daily_net_returns.csv` contains 2,431 aligned development-sample dates and the daily net strategy returns for all 60 scored candidates. Returns are decimal fractions. The column identifiers refer to the rounds in `runs/runs.jsonl`. The matrix includes candidates that failed the qualification screen.
- `runs/runs.jsonl` contains the scored-round identifiers, metrics, eligibility flags, and code hashes. `runs/failed_strategies.jsonl` records failed and near-duplicate submissions that were replaced before scoring. `runs/snapshots/` holds the 60 scored strategies for auditing and code-similarity calculations.
- `outputs/final_strategy.py` and `outputs/final_metrics.json` identify the frozen winner. `runs/oos_validation.json` records the original holdout metrics for the winner and the two price benchmarks. The return path is supplied as `runs/holdout_daily_net_returns.csv` where the original metrics were verified by replay. Raw ETF and index quotations are subject to the data provider's redistribution terms. See `data/universe.json` and `data/README.md` for the input universe and fields used in a replay.

The paper's numerical scripts and selected result files are in `paper/`. The analysis of the archived development matrices runs locally using these files. Running the original frozen-winner backtest requires the relevant licensed quotation inputs in the corresponding model's `data/raw/` directory.

## Reproduce the reported analyses

The environment used to check the bundle was Python 3.11.9. Install dependencies with `python -m pip install -r requirements.txt`. Run commands from the repository root unless specified otherwise. Scripts may overwrite their matching result files. Keep the distributed snapshots in a separate checkout for comparison.

| Results | Commands and corresponding output |
| --- | --- |
| Section 4.1, Section 4.2, Table 1, Figures 1–2 | `python paper/calc_core.py`, `python paper/calc2.py`, `python paper/calc14.py`, then `python paper/make_figs.py`. Outputs include `paper/results.json`, `paper/calc2_out/`, and figures under `paper/manuscript/`. |
| Section 4.3 and Table B.1 | `python paper/sim3.py 4000`. The archived 4,000-replication run is `paper/sim3_out.json`. `paper/calc17.py 5000 2000` also contains the auxiliary dispersion and coverage cases used in Appendix B and Table OA1. |
| Section 4.4 and Table 2 | `python paper/calc18.py`, `python paper/calc19.py 10000`, `python paper/calc20.py 20000`, `python paper/m2_unified_ratio.py`, `python paper/m3_replay_floor.py 20000 1000`, `python paper/calc21.py`, `python paper/m4_corrected_dsr.py A`, and `python paper/m4_corrected_dsr.py B`. The additional DSR variants and counts are in `calc3.py`, `calc10.py`, `calc11.py`, `calc13.py`, and `calc16.py`. Run `python paper/cscv_arch.py` for CSCV PBO. |
| Section 4.5 and Table OA1 | `python paper/calc22.py` for the correlation cutoffs, `python paper/calc17.py 5000 2000` for coverage, `python paper/calc18.py` for near-duplicate aggregation, and `python paper/calc11.py` for the trial-count sensitivity. |
| Section 4.6 and Table 3 | `python paper/table3.py` exports the five reported rows from the original holdout records. The frozen-winner replay command is `python oos_validate.py`, run from its model directory with the original licensed inputs. |
| Table B.2 and Appendix B.2 | `python paper/m4_c_parallel.py launch 2000 0 4` followed by `python paper/m4_c_parallel.py merge 2000`. The launch arguments specify the replication count, starting replication, and worker count. The full computation is intensive. The archived output is `paper/outputs/m4_c_parallel_reps2000.json`. |

For Table 3, the released Claude and GPT holdout paths reproduced the archived metrics. The DeepSeek holdout is documented by its original output record. Its current local quote cache has an incomplete calendar for ETF 513030, and a replay with alternate local inputs did not reproduce the archived returns. The five rows of Table 3 can be regenerated from the archived metrics.
