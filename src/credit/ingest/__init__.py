"""Ingestion, 7-table anti-fanout aggregation, deterministic demo generator, and PostgreSQL 18 loader."""

from credit.ingest.demo_generator import generate_demo_dataset
from credit.ingest.pipeline import IngestResult, run_seven_table_ingest

__all__ = ["IngestResult", "generate_demo_dataset", "run_seven_table_ingest"]
