"""Unit tests for SQLite SceneRepository persistence, filtering, search, and deletion."""

from __future__ import annotations

import json
from pathlib import Path

from src.app.database import init_db
from src.app.repository import SceneRepository
from src.core.config import get_project_paths


def _make_scene_record(
    scene_id: str,
    created_at: str,
    filename: str = "photo.jpg",
    note: str = "",
    apple: int = 0,
    banana: int = 0,
    pear: int = 0,
    orange: int = 0,
    total_kcal: float = 0.0,
) -> dict:
    total = apple + banana + pear + orange
    return {
        "id": scene_id,
        "created_at": created_at,
        "original_filename": filename,
        "image_rel_path": f"images/{scene_id}.jpg",
        "image_width": 640,
        "image_height": 480,
        "note": note,
        "model_name": "yolo26l",
        "conf_threshold": 0.40,
        "inference_ms": 12.3,
        "count_apple": apple,
        "count_banana": banana,
        "count_pear": pear,
        "count_orange": orange,
        "total_count": total,
        "detections_json": json.dumps([]),
        "nutrition_json": json.dumps(
            {
                "source": "USDA FoodData Central (SR Legacy)",
                "source_url": "https://fdc.nal.usda.gov/",
                "basis_grams": 100,
                "items": {},
                "total_mass_g": 0.0,
                "total_kcal": total_kcal,
                "total_protein_g": 0.0,
                "total_fat_g": 0.0,
                "total_carbs_g": 0.0,
                "total_fiber_g": 0.0,
            }
        ),
        "total_kcal": total_kcal,
    }


def test_repository_persists_across_reopen_and_filters(tmp_path: Path) -> None:
    paths = init_db(get_project_paths(tmp_path))
    repo1 = SceneRepository(paths.db_path)

    repo1.create_scene(
        _make_scene_record(
            "scene_1",
            "2026-12-04T10:00:00+00:00",
            filename="morning_plate.jpg",
            note="Завтрак с яблоком",
            apple=2,
            total_kcal=104.0,
        )
    )
    repo1.create_scene(
        _make_scene_record(
            "scene_2",
            "2026-12-04T11:00:00+00:00",
            filename="bunch.png",
            note="Связка бананов на столе",
            banana=3,
            total_kcal=267.0,
        )
    )
    repo1.create_scene(
        _make_scene_record(
            "scene_3",
            "2026-12-04T12:00:00+00:00",
            filename="empty_counter.jpg",
            note="Пустая тарелка без фруктов",
            total_kcal=0.0,
        )
    )
    del repo1

    # Re-open DB via a fresh repository instance (simulating app restart)
    init_db(paths)
    repo2 = SceneRepository(paths.db_path)
    assert repo2.count_scenes() == 3

    all_items, all_total = repo2.list_scenes()
    assert all_total == 3
    assert [r["id"] for r in all_items] == ["scene_3", "scene_2", "scene_1"]

    # Filter by fruit=banana
    banana_items, banana_total = repo2.list_scenes(fruit="banana")
    assert banana_total == 1
    assert banana_items[0]["id"] == "scene_2"

    # Filter by fruit=empty
    empty_items, empty_total = repo2.list_scenes(fruit="empty")
    assert empty_total == 1
    assert empty_items[0]["id"] == "scene_3"

    # Search by note and filename
    q_note, q_note_total = repo2.list_scenes(q="банан")
    assert q_note_total == 1
    assert q_note[0]["id"] == "scene_2"

    q_file, q_file_total = repo2.list_scenes(q="morning_plate")
    assert q_file_total == 1
    assert q_file[0]["id"] == "scene_1"

    # Selected IDs export query
    selected = repo2.get_scenes_by_ids(["scene_1", "scene_3"])
    assert [r["id"] for r in selected] == ["scene_3", "scene_1"]

    # Delete and verify removal across fresh connection
    deleted = repo2.delete_scene("scene_2")
    assert deleted is not None
    assert repo2.get_scene("scene_2") is None
    assert repo2.delete_scene("scene_2") is None
    assert repo2.count_scenes() == 2


def test_legacy_sqlite_migration_adds_new_columns(tmp_path: Path) -> None:
    import sqlite3

    paths = get_project_paths(tmp_path)
    paths.storage_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(paths.db_path))
    conn.executescript(
        """
        CREATE TABLE scenes (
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
        """
    )
    legacy_nutrition = json.dumps(
        {
            "source": "USDA FoodData Central (SR Legacy)",
            "source_url": "https://fdc.nal.usda.gov/",
            "basis_grams": 100,
            "items": {},
            "total_mass_g": 182.0,
            "total_kcal": 94.6,
            "total_protein_g": 0.5,
            "total_fat_g": 0.3,
            "total_carbs_g": 25.1,
            "total_fiber_g": 4.4,
        }
    )
    conn.execute(
        """
        INSERT INTO scenes (
            id, created_at, original_filename, image_rel_path, image_width, image_height,
            note, model_name, conf_threshold, inference_ms, count_apple, count_banana,
            count_pear, count_orange, total_count, detections_json, nutrition_json, total_kcal
        ) VALUES (
            'legacy_1', '2026-12-05T10:00:00+00:00', 'old.jpg', 'images/legacy_1.jpg',
            640, 480, 'old record', 'yolo26l', 0.45, 10.0, 1, 0, 0, 0, 1, '[]', ?, 94.6
        )
        """,
        (legacy_nutrition,),
    )
    conn.commit()
    conn.close()

    init_db(paths)
    repo = SceneRepository(paths.db_path)
    row = repo.get_scene("legacy_1")
    assert row is not None
    assert row["total_mass_g"] == 182.0
    assert row["total_fiber_g"] == 4.4
    assert row["total_vitamin_c_mg"] == 0.0
    assert row["total_potassium_mg"] == 0.0

