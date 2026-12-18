"""Pluggable database adapters with sqlglot dialect normalization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import duckdb
import pandas as pd
import sqlglot


class DatabaseAdapter(ABC):
    """Abstract database execution adapter."""

    dialect: str = "duckdb"

    def normalize_sql(self, sql: str, source_dialect: str | None = None) -> str:
        """Normalize or transpile SQL to this adapter's dialect via sqlglot."""
        read_dialect = source_dialect or self.dialect
        return sqlglot.transpile(sql, read=read_dialect, write=self.dialect)[0]

    @abstractmethod
    def execute_df(self, sql: str) -> pd.DataFrame:
        """Execute a query and return a pandas DataFrame."""

    @abstractmethod
    def execute_rows(self, sql: str) -> list[dict[str, Any]]:
        """Execute a query and return a list of row dicts."""

    @abstractmethod
    def execute_scalar(self, sql: str) -> Any:
        """Execute a query and return the first column of the first row."""

    @abstractmethod
    def execute_ddl(self, sql: str) -> None:
        """Execute a DDL/DML statement (CREATE, INSERT, DROP, etc.)."""

    @abstractmethod
    def register_dataframe(self, name: str, df: pd.DataFrame) -> None:
        """Expose a pandas DataFrame as a queryable table/view."""

    @abstractmethod
    def table_exists(self, name: str) -> bool:
        """Return True if a table or view exists."""

    @abstractmethod
    def list_tables(self) -> list[str]:
        """Return names of queryable tables and views."""

    @abstractmethod
    def get_columns(self, table_name: str) -> list[tuple[str, str]]:
        """Return list of (column_name, dtype_str) for a table or view."""

    @abstractmethod
    def close(self) -> None:
        """Close the underlying connection."""


class DuckDBAdapter(DatabaseAdapter):
    """DuckDB-backed execution adapter."""

    dialect: str = "duckdb"

    def __init__(self, database: str = ":memory:") -> None:
        self._conn = duckdb.connect(database=database)
        self._registered_dfs: dict[str, pd.DataFrame] = {}

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return self._conn

    def execute_df(self, sql: str) -> pd.DataFrame:
        return self._conn.execute(sql).df()

    def execute_rows(self, sql: str) -> list[dict[str, Any]]:
        rel = self._conn.execute(sql)
        if rel.description is None:
            return []
        cols = [d[0] for d in rel.description]
        rows = rel.fetchall()
        return [dict(zip(cols, row)) for row in rows]

    def execute_scalar(self, sql: str) -> Any:
        rel = self._conn.execute(sql)
        row = rel.fetchone()
        return row[0] if row is not None else None

    def execute_ddl(self, sql: str) -> None:
        self._conn.execute(sql)

    def register_dataframe(self, name: str, df: pd.DataFrame) -> None:
        clean_name = name.strip().strip('"').lower()
        # Keep a reference so DuckDB's view remains valid
        self._registered_dfs[clean_name] = df.copy()
        self._conn.register(clean_name, self._registered_dfs[clean_name])

    def table_exists(self, name: str) -> bool:
        clean = name.strip().strip('"').lower()
        if clean in self._registered_dfs:
            return True
        try:
            self._conn.execute(f"SELECT 1 FROM {clean} LIMIT 0")
            return True
        except Exception:
            return False

    def list_tables(self) -> list[str]:
        rows = self._conn.execute("SHOW TABLES").fetchall()
        names = {r[0].lower() for r in rows}
        names.update(self._registered_dfs.keys())
        return sorted(names)

    def get_columns(self, table_name: str) -> list[tuple[str, str]]:
        clean = table_name.strip().strip('"').lower()
        rows = self._conn.execute(f"DESCRIBE {clean}").fetchall()
        return [(r[0].lower(), str(r[1])) for r in rows]

    def close(self) -> None:
        self._conn.close()


class PostgresAdapter(DatabaseAdapter):
    """PostgreSQL adapter backed by psycopg (optional dependency)."""

    dialect: str = "postgres"

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PostgresAdapter requires the optional 'postgres' extra: "
                "install with `pip install claimproof[postgres]`."
            ) from exc
        self._psycopg = psycopg
        self._conn = psycopg.connect(dsn, autocommit=True)

    def execute_df(self, sql: str) -> pd.DataFrame:
        norm_sql = self.normalize_sql(sql, source_dialect="duckdb")
        rows = self.execute_rows(norm_sql)
        return pd.DataFrame(rows)

    def execute_rows(self, sql: str) -> list[dict[str, Any]]:
        with self._conn.cursor() as cur:
            cur.execute(sql)
            if cur.description is None:
                return []
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def execute_scalar(self, sql: str) -> Any:
        with self._conn.cursor() as cur:
            cur.execute(sql)
            row = cur.fetchone()
            return row[0] if row is not None else None

    def execute_ddl(self, sql: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(sql)

    def register_dataframe(self, name: str, df: pd.DataFrame) -> None:
        clean = name.strip().strip('"').lower()
        col_defs = []
        for col, dtype in df.dtypes.items():
            if pd.api.types.is_integer_dtype(dtype):
                pg_type = "BIGINT"
            elif pd.api.types.is_float_dtype(dtype):
                pg_type = "DOUBLE PRECISION"
            elif pd.api.types.is_bool_dtype(dtype):
                pg_type = "BOOLEAN"
            else:
                pg_type = "TEXT"
            col_defs.append(f'"{col}" {pg_type}')
        with self._conn.cursor() as cur:
            cur.execute(f'DROP TABLE IF EXISTS "{clean}"')
            cur.execute(f'CREATE TEMP TABLE "{clean}" ({", ".join(col_defs)})')
            if not df.empty:
                placeholders = ", ".join(["%s"] * len(df.columns))
                insert_sql = f'INSERT INTO "{clean}" VALUES ({placeholders})'
                cur.executemany(insert_sql, [tuple(None if pd.isna(v) else v for v in r) for r in df.itertuples(index=False, name=None)])

    def table_exists(self, name: str) -> bool:
        clean = name.strip().strip('"').lower()
        try:
            self.execute_scalar(f'SELECT 1 FROM "{clean}" LIMIT 0')
            return True
        except Exception:
            return False

    def list_tables(self) -> list[str]:
        rows = self.execute_rows(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema NOT IN ('pg_catalog', 'information_schema')"
        )
        return sorted(r["table_name"].lower() for r in rows)

    def get_columns(self, table_name: str) -> list[tuple[str, str]]:
        clean = table_name.strip().strip('"').lower()
        rows = self.execute_rows(
            "SELECT column_name, data_type FROM information_schema.columns "
            f"WHERE table_name = '{clean}' ORDER BY ordinal_position"
        )
        return [(r["column_name"].lower(), str(r["data_type"])) for r in rows]

    def close(self) -> None:
        self._conn.close()
