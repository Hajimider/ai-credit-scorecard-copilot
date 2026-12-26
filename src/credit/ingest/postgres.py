"""PostgreSQL 18 migration runner and fast COPY-based feature/label publisher."""

from __future__ import annotations

import io
import os
from typing import Any

import pandas as pd

from credit.config import FEATURE_VERSION, build_feature_registry, get_project_root


def _get_psycopg2():
    try:
        import psycopg2
    except ImportError as exc:
        raise RuntimeError("psycopg2-binary is required for PostgreSQL operations") from exc
    return psycopg2


def resolve_database_url(database_url: str | None = None) -> str:
    url = database_url or os.environ.get("DATABASE_URL", "")
    if not url:
        raise ValueError("DATABASE_URL is not configured")
    return url


def migrate_database(database_url: str | None = None) -> list[str]:
    """Execute DDL migration files under sql/staging/001_init_schemas_and_tables.sql."""
    psycopg2 = _get_psycopg2()
    url = resolve_database_url(database_url)
    root = get_project_root()
    sql_files = [
        root / "sql" / "staging" / "001_init_schemas_and_tables.sql",
    ]
    applied: list[str] = []
    with psycopg2.connect(url) as conn, conn.cursor() as cur:
        for sf in sql_files:
            cur.execute(sf.read_text(encoding="utf-8"))
            applied.append(sf.name)
        conn.commit()
    return applied


def _copy_dataframe(cur, table: str, df: pd.DataFrame, columns: list[str]) -> None:
    schema_name, table_name = table.split(".", 1)
    cur.execute(
        """
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = %s AND table_name = %s
        """,
        (schema_name, table_name),
    )
    int_cols = {col for col, dtype in cur.fetchall() if dtype in ("smallint", "integer", "bigint")}
    out = df[columns].copy()
    for col in columns:
        if col in int_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce").round().astype("Int64")

    buf = io.StringIO()
    out.to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    col_sql = ", ".join(columns)
    cur.copy_expert(
        f"COPY {table} ({col_sql}) FROM STDIN WITH (FORMAT CSV, NULL '\\N')",
        buf,
    )


def publish_to_postgres(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    reconciliation: dict[str, Any],
    run_id: str,
    mode: str,
    policy_version: str,
    manifest_relpath: str,
    database_url: str | None = None,
) -> dict[str, int]:
    """Atomically publish fact_application_features, application_labels, and metadata to PostgreSQL 18."""
    psycopg2 = _get_psycopg2()
    url = resolve_database_url(database_url)
    migrate_database(url)

    feat_out = features_df.rename(columns={"SK_ID_CURR": "sk_id_curr"}).copy()
    feat_out.insert(1, "feature_version", FEATURE_VERSION)
    feat_cols = list(feat_out.columns)

    lbl_out = labels_df.rename(columns={"SK_ID_CURR": "sk_id_curr", "TARGET": "target"}).copy()
    if "split_name" not in lbl_out.columns:
        lbl_out["split_name"] = None
    if "income_quartile" not in lbl_out.columns:
        lbl_out["income_quartile"] = None
    lbl_cols = ["sk_id_curr", "target", "split_name", "age_band", "income_quartile", "contract_type"]

    registry = build_feature_registry()

    with psycopg2.connect(url) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE credit.application_labels, credit.fact_application_features;")
        _copy_dataframe(cur, "credit.fact_application_features", feat_out, feat_cols)
        _copy_dataframe(cur, "credit.application_labels", lbl_out, lbl_cols)

        for row in registry:
            cur.execute(
                """
                INSERT INTO credit.feature_registry
                    (feature_name, source_table, cutoff_rule, unit, missing_semantics, sql_version)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (feature_name) DO UPDATE SET
                    source_table = EXCLUDED.source_table,
                    cutoff_rule = EXCLUDED.cutoff_rule,
                    unit = EXCLUDED.unit,
                    missing_semantics = EXCLUDED.missing_semantics,
                    sql_version = EXCLUDED.sql_version,
                    updated_at = NOW();
                """,
                (
                    row["feature_name"],
                    row["source_table"],
                    row["cutoff_rule"],
                    row["unit"],
                    row["missing_semantics"],
                    row["sql_version"],
                ),
            )

        for tbl in reconciliation.get("tables", []):
            cur.execute(
                """
                INSERT INTO credit.reconciliation_log
                    (run_id, mode, table_name, raw_rows, null_key_rows, orphan_key_rows,
                     future_excluded_rows, retained_rows, unique_sk_id_curr,
                     join_step_rows, join_step_unique_keys, symmetric_key_diff)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    run_id,
                    mode,
                    tbl["table"],
                    int(tbl["raw_rows"]),
                    int(tbl["null_key_rows"]),
                    int(tbl["orphan_key_rows"]),
                    int(tbl["future_excluded_rows"]),
                    int(tbl["retained_rows"]),
                    int(tbl["unique_sk_id_curr"]),
                    int(tbl.get("join_step_rows", 0)),
                    int(tbl.get("join_step_unique_keys", 0)),
                    int(tbl.get("left_only_diff", 0)) + int(tbl.get("right_only_diff", 0)),
                ),
            )

        cur.execute(
            """
            INSERT INTO credit.model_releases
                (run_id, mode, input_digest, feature_version, policy_version, manifest_relpath)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id) DO UPDATE SET
                manifest_relpath = EXCLUDED.manifest_relpath,
                published_at = NOW();
            """,
            (
                run_id,
                mode,
                reconciliation["input_digest"],
                FEATURE_VERSION,
                policy_version,
                manifest_relpath,
            ),
        )

        cur.execute("SELECT COUNT(*), COUNT(DISTINCT sk_id_curr) FROM credit.fact_application_features;")
        n_fact, n_distinct = cur.fetchone()
        if n_fact != len(features_df) or n_distinct != len(features_df):
            raise RuntimeError(
                f"PostgreSQL fact table verification failed: count={n_fact}, distinct={n_distinct}, expected={len(features_df)}"
            )
        conn.commit()
    return {"fact_rows": int(n_fact), "fact_unique_keys": int(n_distinct)}
