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
    total_kcal        REAL,
    total_mass_g      REAL NOT NULL DEFAULT 0.0,
    total_protein_g   REAL NOT NULL DEFAULT 0.0,
    total_fat_g       REAL NOT NULL DEFAULT 0.0,
    total_carbs_g     REAL NOT NULL DEFAULT 0.0,
    total_fiber_g     REAL NOT NULL DEFAULT 0.0,
    total_vitamin_c_mg REAL NOT NULL DEFAULT 0.0,
    total_potassium_mg REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_scenes_created_at ON scenes(created_at DESC);
"""

MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("total_mass_g", "REAL NOT NULL DEFAULT 0.0"),
    ("total_protein_g", "REAL NOT NULL DEFAULT 0.0"),
    ("total_fat_g", "REAL NOT NULL DEFAULT 0.0"),
    ("total_carbs_g", "REAL NOT NULL DEFAULT 0.0"),
    ("total_fiber_g", "REAL NOT NULL DEFAULT 0.0"),
    ("total_vitamin_c_mg", "REAL NOT NULL DEFAULT 0.0"),
    ("total_potassium_mg", "REAL NOT NULL DEFAULT 0.0"),
)


def _migrate_scenes_table(conn: sqlite3.Connection) -> None:
    """Safely add nutrition/micronutrient columns to existing SQLite tables."""
    existing = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(scenes);").fetchall()
    }
    added_any = False
    for col_name, col_def in MIGRATION_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE scenes ADD COLUMN {col_name} {col_def};")
            added_any = True

    if added_any:
        import json

        rows = conn.execute("SELECT id, nutrition_json FROM scenes").fetchall()
        for row in rows:
            try:
                nut = json.loads(row["nutrition_json"] or "{}")
            except ValueError:
                continue
            conn.execute(
                """
                UPDATE scenes
                SET total_mass_g = COALESCE(?, total_mass_g),
                    total_protein_g = COALESCE(?, total_protein_g),
                    total_fat_g = COALESCE(?, total_fat_g),
                    total_carbs_g = COALESCE(?, total_carbs_g),
                    total_fiber_g = COALESCE(?, total_fiber_g),
                    total_vitamin_c_mg = COALESCE(?, total_vitamin_c_mg),
                    total_potassium_mg = COALESCE(?, total_potassium_mg)
                WHERE id = ?
                """,
                (
                    float(nut.get("total_mass_g", 0.0) or 0.0),
                    float(nut.get("total_protein_g", 0.0) or 0.0),
                    float(nut.get("total_fat_g", 0.0) or 0.0),
                    float(nut.get("total_carbs_g", 0.0) or 0.0),
                    float(nut.get("total_fiber_g", 0.0) or 0.0),
                    float(nut.get("total_vitamin_c_mg", 0.0) or 0.0),
                    float(nut.get("total_potassium_mg", 0.0) or 0.0),
                    row["id"],
                ),
            )


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL mode and foreign keys enabled."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(paths: ProjectPaths | None = None) -> ProjectPaths:
    """Create storage directories and initialize/migrate the SQLite scenes table."""
    resolved = ensure_storage_dirs(paths or get_project_paths())
    conn = get_connection(resolved.db_path)
    try:
        conn.executescript(SCENES_SCHEMA_SQL)
        _migrate_scenes_table(conn)
        conn.commit()
    finally:
        conn.close()
    return resolved
