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
