# Disclosure-Set Dependence in the Deflated Sharpe Ratio

Replication materials for *Disclosure-Set Dependence in the Deflated Sharpe Ratio: Evidence from LLM-Agent Strategy Searches*, by Qi Zhou, Jiahui Yan, and Yarong Wang.

## Data and code

The `claude`, `chatgpt`, and `deepseek` directories correspond to Claude Sonnet 5.5, GPT-5.6 Sol, and DeepSeek V4.1 Flash. Each directory contains the following materials.

- `outputs/cscv_pbo_60/common_daily_net_returns.csv` contains 2,431 aligned development-sample dates and the daily net strategy returns for all 60 scored candidates. Returns are decimal fractions. The column identifiers refer to the rounds in `runs/runs.jsonl`. The matrix includes candidates that failed the qualification screen.
- `runs/runs.jsonl` contains the scored-round identifiers, metrics, eligibility flags, and code hashes. `runs/failed_strategies.jsonl` records failed and near-duplicate submissions that were replaced before scoring. `runs/snapshots/` holds the 60 scored strategies for auditing and code-similarity calculations.
- `outputs/final_strategy.py` and `outputs/final_metrics.json` identify the frozen winner. `runs/oos_validation.json` records the original holdout metrics for the winner and the two price benchmarks. Raw ETF and index quotations are subject to the data provider's redistribution terms. See `data/universe.json` and `data/README.md` for the input universe and fields used in a replay.

The paper's numerical scripts and selected result files are in `paper/`. The analysis of the archived development matrices runs locally using these files. Running the original frozen-winner backtest requires the relevant licensed quotation inputs in the corresponding model's `data/raw/` directory.

## Experiment protocol

Each model log contains scored rounds 1–60 and one separate holdout record for its frozen winner (359 trading days, January 2025 through June 2026). Claude, GPT, and DeepSeek had 1, 3, and 5 replaced submissions, respectively, within the 60 numbered rounds. Those unsuccessful or duplicate submissions produced no candidate return series. The 61/63/65 counts in Table 2 are a sensitivity calculation that includes such submissions.

The evaluator charges 0.05% (5 basis points) of the amount traded on each buy or sell, subject to a RMB 5 minimum per ETF trade. It applies ETF-specific slippage separately. The formal development and holdout entry points read a fixed local Parquet cache and use the prices as stored. The optional AKShare downloader in `prepare.py` requests `hfq` (back-adjusted prices). That code path does not identify or change the adjustment basis of the fixed inputs used by the formal experiments.

## Reproduce the reported analyses

The environment used to check the bundle was Python 3.11.9. Install dependencies with `python -m pip install -r requirements.txt`. Run commands from the repository root unless specified otherwise. Scripts may overwrite their matching result files. Keep the distributed snapshots in a separate checkout for comparison.

| Results | Commands and corresponding output |
| --- | --- |
| Section 4.1, Section 4.2, Table 1, Figures 1–2 | `python paper/calc_core.py`, `python paper/calc2.py`, `python paper/calc14.py`, then `python paper/make_figs.py`. Outputs include `paper/results.json`, `paper/calc2_out/`, and figures under `paper/manuscript/`. |
| Section 4.3, Table B.1 and Appendix B.3 | `python paper/sim3.py 4000`. The archived 4,000-replication run is `paper/sim3_out.json`. Run `python paper/qualified_noise.py` for the observed-to-noise dispersion ratios and percentiles. `python paper/calc17.py 5000 2000` contains the auxiliary dispersion and coverage cases used in Appendix B and Table OA1. |
| Section 4.4 and Table 2 | `python paper/calc18.py`, `python paper/calc19.py 10000`, `python paper/calc20.py 20000`, `python paper/m2_unified_ratio.py`, `python paper/m3_replay_floor.py 20000 1000`, `python paper/calc21.py`, `python paper/m4_corrected_dsr.py A`, and `python paper/m4_corrected_dsr.py B`. The additional DSR variants and counts are in `calc3.py`, `calc10.py`, `calc11.py`, `calc13.py`, and `calc16.py`. Run `python paper/cscv_arch.py` for CSCV PBO. |
| Section 4.5 and Table OA1 | `python paper/calc22.py` for the correlation cutoffs, `python paper/calc17.py 5000 2000` for coverage, `python paper/calc18.py` for near-duplicate aggregation, and `python paper/calc11.py` for the trial-count sensitivity. |
| Section 4.6 and Table 3 | `python paper/table3.py` exports the five reported rows from the original holdout records. The frozen-winner replay command is `python oos_validate.py`, run from its model directory with the original licensed inputs. |
| Table B.2 and Appendix B.2 | `python paper/m4_c_parallel.py launch 2000 0 4` followed by `python paper/m4_c_parallel.py merge 2000`. The launch arguments specify the replication count, starting replication, and worker count. The full computation is intensive. The archived output is `paper/outputs/m4_c_parallel_reps2000.json`. |

`python paper/table3.py` regenerates all five rows of Table 3 from the three original holdout records. Each record contains the holdout dates, the frozen winner identifier, the code hash, and the recorded metrics.
