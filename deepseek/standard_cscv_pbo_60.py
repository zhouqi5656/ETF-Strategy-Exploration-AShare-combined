"""Standard Sharpe-selection CSCV-PBO for the current strategy candidates.

The script reads the current runs/snapshots and local parquet data,
hard-cuts every input at 2024-12-31, and uses prepare.py's official execution
engine to build one common-day 2015-2024 net-return matrix. It never reads the
2025-2026 OOS period.

Default run:
    python standard_cscv_pbo_60.py

Outputs:
    outputs/cscv_pbo_60/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import traceback
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

import prepare

ROOT = Path(__file__).resolve().parent
SNAPSHOT_DIR = ROOT / "runs" / "snapshots"
DATA_DIR = ROOT / "data" / "raw"
DEFAULT_OUT = ROOT / "outputs" / "cscv_pbo_60"
START_DATE = pd.Timestamp("2015-01-01")
END_DATE = pd.Timestamp("2024-12-31")
LOOKBACK_START = pd.Timestamp("2011-01-01")
SEED = 42


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value).date())
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(jsonable(row))


def sharpe(values: Sequence[float]) -> float:
    """Annualized arithmetic Sharpe; non-finite values are excluded."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0
    std = float(np.std(x, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(x) / std * math.sqrt(252.0))


def midpoint_descending_ranks(scores: Sequence[float]) -> np.ndarray:
    """Midpoint ranks with high score good: best rank=1, worst rank=N.

    Equal scores receive the mean of their occupied descending rank positions.
    Non-finite scores are treated as negative infinity.
    """
    x = np.asarray(scores, dtype=float)
    x = np.where(np.isfinite(x), x, -np.inf)
    order = np.argsort(-x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    position = 0
    while position < len(x):
        end = position + 1
        while end < len(x) and x[order[end]] == x[order[position]]:
            end += 1
        midpoint = ((position + 1) + end) / 2.0
        ranks[order[position:end]] = midpoint
        position = end
    return ranks


def make_blocks(n_rows: int, n_splits: int) -> list[np.ndarray]:
    if n_splits not in (10, 12, 16) or n_splits % 2:
        raise ValueError("n_splits must be one of the supported even values: 10, 12, 16")
    if n_rows < n_splits * 2:
        raise ValueError(f"need at least {n_splits * 2} rows for {n_splits} blocks")
    return [np.asarray(x, dtype=int) for x in np.array_split(np.arange(n_rows), n_splits)]


def enumerate_cscv_splits(n_splits: int):
    """Enumerate every C(S,S/2) IS selection; OOS is its exact complement."""
    all_blocks = tuple(range(n_splits))
    for is_blocks in itertools.combinations(all_blocks, n_splits // 2):
        is_set = set(is_blocks)
        yield is_blocks, tuple(block for block in all_blocks if block not in is_set)


def compute_cscv(return_matrix: pd.DataFrame, n_splits: int = 10) -> dict:
    """Compute standard cross-sectional CSCV-PBO on a date-indexed matrix.

    Each split selects the highest IS-Sharpe candidate. Exact IS ties are broken
    deterministically by candidate label (ascending string). In OOS, all candidates
    are ranked by Sharpe with descending midpoint ranks. For N candidates and OOS
    midpoint rank r (1=best), omega=(N+1-r)/(N+1) and logit=log(omega/(1-omega)).
    Thus an IS winner landing in the OOS worse half has logit < 0. PBO is the
    fraction of exhaustive splits with logit < 0.
    """
    if not isinstance(return_matrix, pd.DataFrame) or return_matrix.shape[1] < 2:
        raise ValueError("CSCV requires a DataFrame with at least two candidates")
    matrix = return_matrix.astype(float)
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("return matrix must be finite and complete")
    labels = [str(c) for c in matrix.columns]
    blocks = make_blocks(len(matrix), n_splits)
    details: list[dict] = []
    winners: Counter[str] = Counter()
    n_candidates = len(labels)

    for split_id, (is_blocks, oos_blocks) in enumerate(enumerate_cscv_splits(n_splits), 1):
        is_idx = np.concatenate([blocks[i] for i in is_blocks])
        oos_idx = np.concatenate([blocks[i] for i in oos_blocks])
        is_scores = np.array([sharpe(matrix.iloc[is_idx, j]) for j in range(n_candidates)])
        oos_scores = np.array([sharpe(matrix.iloc[oos_idx, j]) for j in range(n_candidates)])
        best_score = float(np.max(is_scores))
        tied = [j for j, score in enumerate(is_scores) if np.isclose(score, best_score, rtol=0, atol=1e-12)]
        winner_idx = min(tied, key=lambda j: labels[j])
        winner = labels[winner_idx]
        oos_ranks = midpoint_descending_ranks(oos_scores)
        rank = float(oos_ranks[winner_idx])
        omega = float((n_candidates + 1.0 - rank) / (n_candidates + 1.0))
        logit = float(math.log(omega / (1.0 - omega)))
        winners[winner] += 1
        details.append({
            "split_id": split_id,
            "is_blocks": ",".join(map(str, is_blocks)),
            "oos_blocks": ",".join(map(str, oos_blocks)),
            "is_observations": len(is_idx),
            "oos_observations": len(oos_idx),
            "winner": winner,
            "winner_is_sharpe": float(is_scores[winner_idx]),
            "winner_oos_sharpe": float(oos_scores[winner_idx]),
            "winner_oos_midpoint_rank": rank,
            "winner_oos_rank_percentile_good": omega,
            "logit": logit,
            "overfit": logit < 0.0,
        })
    logits = np.array([row["logit"] for row in details])
    return {
        "n_splits": n_splits,
        "n_candidates": n_candidates,
        "n_observations": len(matrix),
        "split_count": len(details),
        "expected_split_count": math.comb(n_splits, n_splits // 2),
        "pbo": float(np.mean(logits < 0.0)),
        "median_logit": float(np.median(logits)),
        "mean_logit": float(np.mean(logits)),
        "details": details,
        "winner_frequency": [
            {"candidate": label, "wins": winners.get(label, 0), "frequency": winners.get(label, 0) / len(details)}
            for label in sorted(labels)
        ],
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_candidate_records() -> list[dict]:
    """发现候选策略：直接读取本次重跑生成的 runs/snapshots/round_N_train.py。

    不依赖任何旧派生清单，直接使用本次搜索产生的真实轮次快照。
    每个快照现算 SHA-256 写入审计记录（用于结果包自证，而非比对旧哈希）。
    """
    files = sorted(SNAPSHOT_DIR.glob("round_*_train.py"),
                   key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or 0))
    if not files:
        raise FileNotFoundError(
            f"no round_*_train.py under {SNAPSHOT_DIR}; run the 60-round search first")
    records = []
    for path in files:
        rid = int("".join(ch for ch in path.stem if ch.isdigit()) or 0)
        try:
            rel = str(path.resolve().relative_to(ROOT))
        except ValueError:
            rel = str(path)
        records.append({"round_id": rid, "snapshot_path": rel, "sha256": _sha256(path)})
    return records


def candidate_row(record: dict) -> dict:
    rid = int(record["round_id"])
    return {
        "round_id": rid,
        "round_label": f"R{rid}",
        "snapshot_path": record["snapshot_path"],
        "sha256": record["sha256"],
        "status": "pending",
        "error_type": "",
        "error_message": "",
        "traceback": "",
    }


def load_strategy(row: dict) -> Callable:
    p = Path(row["snapshot_path"])
    path = p if p.is_absolute() else (ROOT / p)
    if not path.exists():
        raise FileNotFoundError(path)
    name = f"cscv_round_{row['round_id']}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # 快照内策略函数名以 strategy_ 开头（iterate.py 约定）
    fn = None
    for attr in dir(module):
        if attr.startswith("strategy_") and callable(getattr(module, attr)):
            fn = getattr(module, attr); break
    if fn is None:
        raise TypeError(f"no strategy_* function in {path}")
    return fn


def load_local_data_hard_cut() -> list[dict]:
    """Populate prepare cache from local parquet only, physically excluding OOS."""
    cache: dict[str, pd.DataFrame] = {}
    data_manifest: list[dict] = []
    mapping = {**{e: e for e in prepare.ETFS}, "benchmark": prepare.BENCHMARK_INDEX,
               "csi_all_share": prepare.CSI_ALL_SHARE}
    for key, stem in mapping.items():
        path = DATA_DIR / f"{stem}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"required local parquet missing: {path}")
        frame = pd.read_parquet(
            path, filters=[("date", "<=", END_DATE)]
        ).copy()
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame[frame["date"] <= END_DATE].sort_values("date").reset_index(drop=True)
        if len(frame) and frame["date"].max() > END_DATE:
            raise AssertionError("OOS hard cut failed")
        if "pct_change" not in frame:
            frame["pct_change"] = frame["close"].pct_change()
        cache[key] = frame
        data_manifest.append({"key": key, "file": str(path), "rows_after_cut": len(frame),
                              "start": frame["date"].min(), "end": frame["date"].max(),
                              "hard_cut": str(END_DATE.date())})
    prepare._data_cache = cache
    prepare._regime_cache = None
    return data_manifest


def prepare_walk_forward_data() -> dict[int, dict]:
    """复现开发回测口径：每个窗口独立warmup、独立状态、独立因子历史。"""
    windows = {}
    for window in prepare.WINDOWS:
        data = prepare._load_full_window_data(window.id)
        windows[window.id] = prepare._compute_all_factors_for_audit(data)
    return windows


def build_return_matrix(records: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    rows = [candidate_row(record) for record in records]
    window_data = prepare_walk_forward_data()
    series: list[pd.Series] = []
    for row in rows:
        label = row["round_label"]
        print(f"Running {label} (snapshot {row['snapshot_path']})", flush=True)
        try:
            fn = load_strategy(row)
            annual_parts = []
            for window in prepare.WINDOWS:
                data = window_data[window.id]
                returns, weights = prepare._run_strategy_on_data(
                    fn, data, conservative_cost=False
                )
                evaluated = prepare._evaluate_backtest_period(
                    returns, weights, data, window.test_start, window.test_end, n_trials=60
                )
                if "error" in evaluated:
                    raise ValueError(f"W{window.id}: {evaluated['error']}")
                part_dates = pd.to_datetime(evaluated["dates"])
                part_values = np.asarray(evaluated["returns"], dtype=float)
                if len(part_dates) != len(part_values) or not np.isfinite(part_values).all():
                    raise ValueError(f"W{window.id}: invalid official-engine return series")
                annual_parts.append(pd.Series(part_values, index=part_dates))
            candidate_returns = pd.concat(annual_parts).sort_index()
            if candidate_returns.index.has_duplicates:
                raise ValueError("walk-forward test dates overlap")
            dates = pd.to_datetime(candidate_returns.index)
            values = candidate_returns.to_numpy(dtype=float)
            if len(dates) != len(values) or len(values) < 2 or not np.isfinite(values).all():
                raise ValueError("invalid official-engine return series")
            series.append(pd.Series(values, index=dates, name=label))
            row["status"] = "success"
            row["observations"] = len(values)
            row["return_start"] = dates.min()
            row["return_end"] = dates.max()
        except Exception as exc:  # every candidate failure must be preserved in outputs
            row["status"] = "failed"
            row["error_type"] = type(exc).__name__
            row["error_message"] = str(exc)
            row["traceback"] = traceback.format_exc()
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
    if len(series) < 2:
        raise RuntimeError(f"only {len(series)} candidates succeeded; at least 2 are required")
    matrix = pd.concat(series, axis=1, join="inner").sort_index()
    matrix = matrix.loc[(matrix.index >= START_DATE) & (matrix.index <= END_DATE)]
    if matrix.empty or matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("common-day matrix is empty or incomplete")
    return matrix, rows


def block_rows(matrix: pd.DataFrame, n_splits: int) -> list[dict]:
    result = []
    for block_id, indices in enumerate(make_blocks(len(matrix), n_splits)):
        result.append({"block_id": block_id, "observations": len(indices),
                       "start": matrix.index[indices[0]], "end": matrix.index[indices[-1]]})
    return result


def render_markdown(summary: dict, candidate_rows: list[dict], blocks: list[dict]) -> str:
    failed = [row for row in candidate_rows if row["status"] != "success"]
    lines = [
        f"# Standard CSCV-PBO — Search Candidates (R{summary['candidate_round_min']}..R{summary['candidate_round_max']})", "",
        f"- Analysis period: {summary['period_start']} to {summary['period_end']} (local parquet hard-cut at 2024-12-31)",
        f"- Candidates requested / successful / failed: {summary['candidates_requested']} / {summary['candidates_successful']} / {summary['candidates_failed']}",
        f"- Common trading days: {summary['n_observations']}",
        f"- Blocks S: {summary['n_splits']}; exhaustive splits: {summary['split_count']} = C({summary['n_splits']},{summary['n_splits']//2})",
        f"- Standard Sharpe-selection PBO: **{summary['pbo']:.6f}**", "",
        "## Definition", "",
        "For every exhaustive half-block IS selection, the candidate with the highest annualized arithmetic Sharpe is selected; exact IS ties are broken by ascending candidate label. In OOS, all candidates receive descending midpoint ranks (rank 1 is best). For N candidates and winner rank r, `omega=(N+1-r)/(N+1)` and `logit=ln(omega/(1-omega))`. The OOS worse half therefore has `logit < 0`; PBO is its split proportion.", "",
        "## Blocks", "", "| Block | Observations | Start | End |", "|---:|---:|---|---|",
    ]
    for row in blocks:
        lines.append(f"| {row['block_id']} | {row['observations']} | {pd.Timestamp(row['start']).date()} | {pd.Timestamp(row['end']).date()} |")
    lines.extend(["", "## Failed candidates", ""])
    if failed:
        lines.extend(["| Round | Snapshot | Error |", "|---|---|---|"])
        for row in failed:
            lines.append(f"| {row['round_label']} | {row['snapshot_path']} | {row['error_type']}: {row['error_message']} |")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def run(output_dir: Path = DEFAULT_OUT, n_splits: int = 10) -> dict:
    prepare.seed_everything(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_manifest = load_local_data_hard_cut()
    records = load_candidate_records()
    matrix, candidates = build_return_matrix(records)
    cscv = compute_cscv(matrix, n_splits=n_splits)
    blocks = block_rows(matrix, n_splits)
    failed = [row for row in candidates if row["status"] != "success"]
    summary = {
        "method": "standard_cross_sectional_cscv_sharpe_selection",
        "seed": SEED,
        "period_start": str(matrix.index.min().date()),
        "period_end": str(matrix.index.max().date()),
        "oos_2025_2026_read": False,
        "local_parquet_hard_cut": str(END_DATE.date()),
        "engine_execution": "prepare._run_strategy_on_data",
        "engine_evaluation": "prepare._evaluate_backtest_period",
        "ranking_direction": "descending Sharpe; rank 1 is best",
        "tie_policy": "OOS midpoint ranks; IS exact ties broken by ascending round label",
        "overfit_rule": "winner OOS logit < 0",
        "candidates_requested": len(candidates),
        "candidates_successful": len(candidates) - len(failed),
        "candidates_failed": len(failed),
        "candidate_round_min": min(int(row["round_id"]) for row in candidates),
        "candidate_round_max": max(int(row["round_id"]) for row in candidates),
        **{key: value for key, value in cscv.items() if key not in ("details", "winner_frequency")},
    }
    write_rows(output_dir / "data_manifest.csv", data_manifest)
    write_rows(output_dir / "candidates.csv", candidates)
    matrix_out = matrix.copy()
    matrix_out.index.name = "date"
    matrix_out.reset_index().to_parquet(output_dir / "common_daily_net_returns.parquet", index=False)
    matrix_out.reset_index().to_csv(output_dir / "common_daily_net_returns.csv", index=False, encoding="utf-8-sig")
    write_rows(output_dir / "blocks.csv", blocks)
    write_rows(output_dir / "split_details.csv", cscv["details"])
    write_rows(output_dir / "winner_frequency.csv", cscv["winner_frequency"])
    write_rows(output_dir / "summary.csv", [summary])
    write_json(output_dir / "summary.json", {"summary": summary, "failed_candidates": failed,
                                               "blocks": blocks, "winner_frequency": cscv["winner_frequency"]})
    (output_dir / "report.md").write_text(render_markdown(summary, candidates, blocks), encoding="utf-8")
    print(json.dumps(jsonable(summary), ensure_ascii=False, indent=2), flush=True)
    print(f"Saved outputs under {output_dir}", flush=True)
    return {"summary": summary, "candidates": candidates, "output_dir": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=int, choices=(10, 12, 16), default=10)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run(args.output_dir, args.splits)


if __name__ == "__main__":
    main()
