"""Rewrite data/scotus.duckdb into a fresh file to reclaim space left by rebuilds and updates.

DuckDB doesn't shrink a file after CREATE OR REPLACE / UPDATE, and GitHub rejects files over
100 MB, so run this last, before committing.

Run: uv run build/compact_db.py
"""

from pathlib import Path

import duckdb

DB = Path(__file__).resolve().parent.parent / "data" / "scotus.duckdb"
TMP = DB.with_suffix(".compact.duckdb")


def main() -> None:
    before = DB.stat().st_size
    TMP.unlink(missing_ok=True)
    con = duckdb.connect()
    con.execute(f"ATTACH '{DB}' AS src (READ_ONLY)")
    con.execute(f"ATTACH '{TMP}' AS dst")
    con.execute("COPY FROM DATABASE src TO dst")
    con.close()
    TMP.replace(DB)
    print(f"{before / 1e6:.0f} MB -> {DB.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
