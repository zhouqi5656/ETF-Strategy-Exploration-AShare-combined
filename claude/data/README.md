# Local market data

Place the 30 ETF Parquet files and the two benchmark files listed in `universe.json` under `data/raw/`.

Required columns are `date`, `open`, `high`, `low`, `close`, `volume`, and `pct_change`; an `amount` column may also be present. Development scans apply a Parquet date predicate ending at 2024-12-31, so sealed observations are not loaded into memory during the search.

Market data may be subject to vendor redistribution restrictions. The repository ignores Parquet files by default.
