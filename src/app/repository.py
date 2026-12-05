"""SQLite repository for persisted FruitLens scenes."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from src.app.database import get_connection
from src.core.constants import CLASS_NAMES

FRUIT_COUNT_COLUMNS: dict[str, str] = {name: f"count_{name}" for name in CLASS_NAMES}


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SceneRepository:
    """Data-access layer over the SQLite `scenes` table."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def create_scene(self, record: dict[str, Any]) -> dict[str, Any]:
        """Insert a new scene atomically and return the stored row."""
        payload = dict(record)
        nut_raw: dict[str, Any] = {}
        if payload.get("nutrition_json"):
            try:
                nut_raw = json.loads(str(payload["nutrition_json"]))
            except ValueError:
                nut_raw = {}

        for key in (
            "total_mass_g",
            "total_protein_g",
            "total_fat_g",
            "total_carbs_g",
            "total_fiber_g",
            "total_vitamin_c_mg",
            "total_potassium_mg",
        ):
            payload.setdefault(key, float(nut_raw.get(key, 0.0) or 0.0))

        sql = """
        INSERT INTO scenes (
            id, created_at, original_filename, image_rel_path,
            image_width, image_height, note, model_name, conf_threshold,
            inference_ms, count_apple, count_banana, count_pear, count_orange,
            total_count, detections_json, nutrition_json, total_kcal,
            total_mass_g, total_protein_g, total_fat_g, total_carbs_g,
            total_fiber_g, total_vitamin_c_mg, total_potassium_mg
        ) VALUES (
            :id, :created_at, :original_filename, :image_rel_path,
            :image_width, :image_height, :note, :model_name, :conf_threshold,
            :inference_ms, :count_apple, :count_banana, :count_pear, :count_orange,
            :total_count, :detections_json, :nutrition_json, :total_kcal,
            :total_mass_g, :total_protein_g, :total_fat_g, :total_carbs_g,
            :total_fiber_g, :total_vitamin_c_mg, :total_potassium_mg
        )
        """
        with contextlib.closing(get_connection(self.db_path)) as conn:
            with conn:
                conn.execute(sql, payload)
            row = conn.execute("SELECT * FROM scenes WHERE id = ?", (payload["id"],)).fetchone()
            return dict(row)

    def list_scenes(
        self,
        fruit: str | None = None,
        q: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List scenes filtered by fruit presence ('apple'..'orange'|'empty') and query."""
        clauses: list[str] = []
        params: list[Any] = []

        if fruit:
            if fruit == "empty":
                clauses.append("total_count = 0")
            elif fruit in FRUIT_COUNT_COLUMNS:
                col = FRUIT_COUNT_COLUMNS[fruit]
                clauses.append(f"{col} > 0")
            else:
                raise ValueError(f"Unsupported fruit filter: {fruit}")

        if q and q.strip():
            escaped = f"%{_escape_like(q.strip())}%"
            clauses.append(
                "(LOWER(note) LIKE LOWER(?) ESCAPE '\\' "
                "OR LOWER(original_filename) LIKE LOWER(?) ESCAPE '\\')"
            )
            params.extend([escaped, escaped])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with contextlib.closing(get_connection(self.db_path)) as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM scenes {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT * FROM scenes
                {where_sql}
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()
            return [dict(r) for r in rows], total

    def get_scene(self, scene_id: str) -> dict[str, Any] | None:
        """Fetch a single scene by ID, or None if missing."""
        with contextlib.closing(get_connection(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM scenes WHERE id = ?", (scene_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_scenes_by_ids(self, scene_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Fetch selected scenes by IDs (or all scenes when scene_ids is None/empty)."""
        with contextlib.closing(get_connection(self.db_path)) as conn:
            if not scene_ids:
                rows = conn.execute(
                    "SELECT * FROM scenes ORDER BY created_at DESC, rowid DESC"
                ).fetchall()
                return [dict(r) for r in rows]

            placeholders = ", ".join("?" for _ in scene_ids)
            rows = conn.execute(
                f"""
                SELECT * FROM scenes
                WHERE id IN ({placeholders})
                ORDER BY created_at DESC, rowid DESC
                """,
                list(scene_ids),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_scene(self, scene_id: str) -> dict[str, Any] | None:
        """Delete a scene by ID and return the deleted row metadata, or None if missing."""
        with contextlib.closing(get_connection(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM scenes WHERE id = ?", (scene_id,)).fetchone()
            if row is None:
                return None
            with conn:
                conn.execute("DELETE FROM scenes WHERE id = ?", (scene_id,))
            return dict(row)

    def count_scenes(self) -> int:
        """Return total number of saved scenes."""
        with contextlib.closing(get_connection(self.db_path)) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0])

    def list_scenes_nutrition_rows(self) -> list[dict[str, Any]]:
        """Fetch timestamps and aggregated nutrition columns for diary aggregation."""
        with contextlib.closing(get_connection(self.db_path)) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, total_count, total_kcal, total_mass_g,
                       total_protein_g, total_fat_g, total_carbs_g,
                       total_fiber_g, total_vitamin_c_mg, total_potassium_mg,
                       nutrition_json
                FROM scenes
                ORDER BY created_at DESC, rowid DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]
