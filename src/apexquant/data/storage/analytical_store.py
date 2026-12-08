"""Analytical Columnar Dataset Store (Parquet + DuckDB with gzip CSV/SQLite fallback)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd

from ...core.config import settings
from ...core.versioning import hash_dataframe


class AnalyticalDatasetStore:
    """Versioned columnar storage using Parquet + DuckDB with compressed CSV/SQLite fallback."""

    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = base_dir or (settings.project_root / settings.storage.parquet_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.has_pyarrow = self._check_module("pyarrow")
        self.has_duckdb = self._check_module("duckdb")

    @staticmethod
    def _check_module(name: str) -> bool:
        try:
            __import__(name)
            return True
        except ImportError:
            return False

    @staticmethod
    def compute_dataframe_checksum(df: pd.DataFrame) -> str:
        """Computes canonical SHA-256 checksum over sorted column names and rows."""
        return hash_dataframe(df)

    def save_dataset(self, name: str, df: pd.DataFrame, version: Optional[str] = None) -> Dict[str, Any]:
        """Persists DataFrame as versioned Parquet (or compressed CSV fallback) and returns manifest."""
        checksum = self.compute_dataframe_checksum(df)
        ver = version or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{checksum[:8]}"
        safe_name = name.replace("/", "_").replace("\\", "_").replace(":", "_")
        target_dir = self.base_dir / safe_name
        target_dir.mkdir(parents=True, exist_ok=True)

        if self.has_pyarrow:
            file_path = target_dir / f"{ver}.parquet"
            df.to_parquet(file_path, index=True)
            fmt = "parquet"
        else:
            file_path = target_dir / f"{ver}.csv.gz"
            df.to_csv(file_path, index=True, compression="gzip")
            fmt = "csv.gz"

        return {
            "dataset_version": ver,
            "checksum_sha256": checksum,
            "format": fmt,
            "path": file_path,
            "rows": int(len(df)),
        }

    def load_dataset(self, path: Path) -> pd.DataFrame:
        """Loads a saved dataset artifact by file extension."""
        if str(path).endswith(".parquet") and self.has_pyarrow:
            return pd.read_parquet(path)
        return pd.read_csv(path, index_col=0, parse_dates=True)

    def query_dataframe(self, df: pd.DataFrame, sql_query: str, table_name: str = "dataset") -> pd.DataFrame:
        """Runs analytical SQL using DuckDB when installed, otherwise in-memory SQLite."""
        if self.has_duckdb:
            import duckdb  # type: ignore

            con = duckdb.connect(database=":memory:")
            try:
                con.register(table_name, df.reset_index())
                return con.execute(sql_query).df()
            finally:
                con.close()

        with sqlite3.connect(":memory:") as sq_con:
            df.reset_index().to_sql(table_name, sq_con, index=False, if_exists="replace")
            return pd.read_sql_query(sql_query, sq_con)

    def query_parquet_file(self, path: Path, sql_where: str = "TRUE") -> pd.DataFrame:
        """Directly scans a stored Parquet artifact via DuckDB SQL pushdown when available."""
        if self.has_duckdb and str(path).endswith(".parquet"):
            import duckdb  # type: ignore

            con = duckdb.connect(database=":memory:")
            try:
                rel = con.read_parquet(str(path))
                if sql_where and sql_where.strip().upper() != "TRUE":
                    rel = rel.filter(sql_where)
                return rel.df()
            finally:
                con.close()
        df = self.load_dataset(path)
        return df
