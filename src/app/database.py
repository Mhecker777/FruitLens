"""SQLite connection management and schema initialization for FruitLens."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.core.config import ProjectPaths, ensure_storage_dirs, get_project_paths

SCENES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scenes (
    id                TEXT PRIMARY KEY,
    created_at        TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    image_rel_path    TEXT NOT NULL,
    image_width       INTEGER NOT NULL,
    image_height      INTEGER NOT NULL,
    note              TEXT NOT NULL DEFAULT '',
    model_name        TEXT NOT NULL,
    conf_threshold    REAL NOT NULL,
    inference_ms      REAL NOT NULL,
    count_apple       INTEGER NOT NULL DEFAULT 0,
    count_banana      INTEGER NOT NULL DEFAULT 0,
    count_pear        INTEGER NOT NULL DEFAULT 0,
    count_orange      INTEGER NOT NULL DEFAULT 0,
    total_count       INTEGER NOT NULL DEFAULT 0,
    detections_json   TEXT NOT NULL,
    nutrition_json    TEXT NOT NULL,
    total_kcal        REAL
);
CREATE INDEX IF NOT EXISTS idx_scenes_created_at ON scenes(created_at DESC);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL mode and foreign keys enabled."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(paths: ProjectPaths | None = None) -> ProjectPaths:
    """Create storage directories and initialize the SQLite scenes table."""
    resolved = ensure_storage_dirs(paths or get_project_paths())
    conn = get_connection(resolved.db_path)
    try:
        conn.executescript(SCENES_SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return resolved
