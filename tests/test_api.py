"""Integration tests for FruitLens FastAPI REST endpoints."""

from __future__ import annotations

import csv
import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from src.app.main import create_app
from src.app.routes import get_scene_service
from src.app.services import SceneService, build_diet_recommendation
from src.core.config import ProjectPaths


def _encode_image(
    width: int,
    height: int,
    fmt: str = "JPEG",
    color: tuple[int, ...] = (220, 60, 40),
    exif_orientation: int | None = None,
) -> bytes:
    mode = "RGBA" if fmt == "PNG" and len(color) == 4 else "RGB"
    img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation  # Orientation tag
        img.save(buf, format=fmt, exif=exif)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def test_health_and_nutrition_reference(api_client: TestClient) -> None:
    root_resp = api_client.get("/")
    assert root_resp.status_code == 200
    assert "FruitLens" in root_resp.text
    assert "brand-title-accent" in root_resp.text
    assert "/static/favicon.svg" in root_resp.text
    assert "http://" not in root_resp.text and "https://" not in root_resp.text
    assert "toggle-confidence" in root_resp.text
    assert "btn-reset-medium" in root_resp.text
    assert "today-diary-card" in root_resp.text
    assert "tech-badge" not in root_resp.text
    assert "meta-resolution" not in root_resp.text
    assert "badge-latency" not in root_resp.text
    assert "history-sort" in root_resp.text
    assert "btn-copy-summary" in root_resp.text
    assert "usda-source-visible" in root_resp.text
    assert "retail-audit-card" in root_resp.text
    assert "btn-retail-draw-zone" in root_resp.text
    assert "retail-misplaced-banner" in root_resp.text
    assert "btn-download-canvas" in root_resp.text
    assert "tab-btn-debug" in root_resp.text
    assert "tab-debug" in root_resp.text
    assert "debug-canvas" in root_resp.text

    css_resp = api_client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "--color-apple" in css_resp.text
    assert ".macro-balance-bar" in css_resp.text

    favicon_resp = api_client.get("/static/favicon.svg")
    assert favicon_resp.status_code == 200
    assert "image/svg+xml" in favicon_resp.headers.get("content-type", "")
    assert "fruitGrad" in favicon_resp.text

    favicon_ico_resp = api_client.get("/favicon.ico")
    assert favicon_ico_resp.status_code == 200
    assert "image/svg+xml" in favicon_ico_resp.headers.get("content-type", "")

    logo_resp = api_client.get("/static/logo.svg")
    assert logo_resp.status_code == 200
    assert "Fruit" in logo_resp.text and "Lens" in logo_resp.text

    js_resp = api_client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "FruitCanvasRenderer" in js_resp.text
    assert "getSuggestedGrams" in js_resp.text
    assert "sortHistoryItems" in js_resp.text
    assert "setHighlightedClass" in js_resp.text
    assert "computeRetailZones" in js_resp.text
    assert "computeMisplacedDetections" in js_resp.text
    assert "saveRetailConfig" in js_resp.text
    assert "runDebugJob" in js_resp.text

    health_resp = api_client.get("/api/health")
    assert health_resp.status_code == 200
    h = health_resp.json()
    assert h["status"] == "ok"
    assert h["model_name"] == "yolo26l"
    assert h["saved_scenes_count"] == 0
    assert h["detector_loaded"] is True
    assert "contours_enabled" not in h

    ref_resp = api_client.get("/api/nutrition/reference")
    assert ref_resp.status_code == 200
    ref = ref_resp.json()
    assert ref["basis_grams"] == 100
    assert ref["items"]["apple"]["fdc_id"] == 171688


def test_rejects_invalid_uploads_with_400(api_client: TestClient) -> None:
    # Plain text masquerading as JPEG
    r1 = api_client.post(
        "/api/analyze",
        files={"file": ("not_an_image.jpg", b"hello world", "image/jpeg")},
    )
    assert r1.status_code == 400

    # Empty file
    r2 = api_client.post(
        "/api/analyze",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert r2.status_code == 400

    # Unsupported MIME type (PDF)
    r3 = api_client.post(
        "/api/analyze",
        files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert r3.status_code == 400

    # Unsupported image format (GIF)
    gif_buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 100, 50)).save(gif_buf, format="GIF")
    r4 = api_client.post(
        "/api/analyze",
        files={"file": ("anim.gif", gif_buf.getvalue(), "image/gif")},
    )
    assert r4.status_code == 400


def test_png_and_exif_transposed_jpeg_analyze(api_client: TestClient) -> None:
    # PNG with RGBA alpha channel
    png_bytes = _encode_image(140, 100, fmt="PNG", color=(250, 200, 30, 200))
    r_png = api_client.post(
        "/api/analyze",
        files={"file": ("plate.png", png_bytes, "image/png")},
    )
    assert r_png.status_code == 200
    data_png = r_png.json()
    assert data_png["width"] == 140
    assert data_png["height"] == 100
    assert data_png["total_count"] == 2
    assert "contour_xy" not in data_png["detections"][0]

    # JPEG with EXIF Orientation=6 (90 deg CW -> 120x80 becomes 80x120)
    exif_bytes = _encode_image(120, 80, fmt="JPEG", color=(200, 50, 50), exif_orientation=6)
    r_exif = api_client.post(
        "/api/analyze",
        files={"file": ("rotated.jpg", exif_bytes, "image/jpeg")},
    )
    assert r_exif.status_code == 200
    data_exif = r_exif.json()
    assert data_exif["width"] == 80
    assert data_exif["height"] == 120


def test_full_lifecycle_analyze_save_list_detail_media_export_delete(
    api_client: TestClient, temp_paths: ProjectPaths
) -> None:
    # 1. Analyze positive image
    jpg_bytes = _encode_image(200, 150, fmt="JPEG", color=(210, 60, 40))
    a1 = api_client.post(
        "/api/analyze",
        files={"file": ("фрукты_тарелка.jpg", jpg_bytes, "image/jpeg")},
    )
    assert a1.status_code == 200
    analyze1 = a1.json()
    assert analyze1["total_count"] == 2
    assert set(analyze1["estimated_portion_grams"].keys()) == {"apple", "banana"}
    assert analyze1["estimated_portion_grams"]["apple"] > 0
    assert analyze1["detections"][0]["caliber"] in {"small", "medium", "large"}

    # Preview tmp image is accessible
    tmp_resp = api_client.get(analyze1["preview_url"])
    assert tmp_resp.status_code == 200

    # Negative portion weight must fail with 400
    bad_save = api_client.post(
        "/api/scenes",
        json={"upload_id": analyze1["upload_id"], "note": "bad", "portion_grams": {"apple": -10}},
    )
    assert bad_save.status_code == 400

    # 2. Save positive scene with portion_grams
    s1 = api_client.post(
        "/api/scenes",
        json={
            "upload_id": analyze1["upload_id"],
            "note": "Яблоки и банан на кухне",
            "portion_grams": {"apple": 100.0, "banana": 100.0},
        },
    )
    assert s1.status_code == 201
    scene1 = s1.json()
    assert scene1["counts"] == {"apple": 1, "banana": 1, "pear": 0, "orange": 0}
    assert scene1["total_kcal"] == 141.0  # 52.0 + 89.0
    assert scene1["nutrition"]["total_mass_g"] == 200.0
    assert scene1["total_vitamin_c_mg"] == 13.3  # 4.6 + 8.7
    assert scene1["total_potassium_mg"] == 465.0  # 107.0 + 358.0

    # Today diary reflects saved scene immediately
    diary_resp = api_client.get("/api/diary/today?tz_offset_minutes=0")
    assert diary_resp.status_code == 200
    diary = diary_resp.json()
    assert diary["scenes_count"] == 1
    assert diary["kcal"]["current"] == 141.0
    assert diary["vitamin_c_mg"]["current"] == 13.3
    assert diary["potassium_mg"]["current"] == 465.0

    # 3. Analyze & save an empty scene (0 objects)
    black_bytes = _encode_image(160, 120, fmt="JPEG", color=(0, 0, 0))
    a2 = api_client.post(
        "/api/analyze",
        files={"file": ("empty_table.jpg", black_bytes, "image/jpeg")},
    )
    assert a2.status_code == 200
    analyze2 = a2.json()
    assert analyze2["total_count"] == 0
    assert analyze2["detections"] == []

    s2 = api_client.post(
        "/api/scenes",
        json={"upload_id": analyze2["upload_id"], "note": "Пустой стол", "portion_grams": {}},
    )
    assert s2.status_code == 201
    scene2 = s2.json()
    assert scene2["total_count"] == 0
    assert scene2["total_kcal"] == 0.0

    # 4. List & filter
    list_all = api_client.get("/api/scenes")
    assert list_all.status_code == 200
    assert list_all.json()["total"] == 2

    list_empty = api_client.get("/api/scenes?fruit=empty")
    assert list_empty.status_code == 200
    assert list_empty.json()["total"] == 1
    assert list_empty.json()["items"][0]["id"] == scene2["id"]

    list_apple = api_client.get("/api/scenes?fruit=apple&q=кухне")
    assert list_apple.status_code == 200
    assert list_apple.json()["total"] == 1
    assert list_apple.json()["items"][0]["id"] == scene1["id"]

    # 5. Detail + Media 200
    detail = api_client.get(f"/api/scenes/{scene1['id']}")
    assert detail.status_code == 200
    assert detail.json()["id"] == scene1["id"]

    media = api_client.get(scene1["image_url"])
    assert media.status_code == 200
    assert media.headers["content-type"].startswith("image/jpeg")

    # 6. Export selected CSV (utf-8-sig with Cyrillic) & full JSON
    exp_csv = api_client.get(f"/api/export?format=csv&ids={scene1['id']}")
    assert exp_csv.status_code == 200
    assert "attachment;" in exp_csv.headers["content-disposition"]
    assert exp_csv.content.startswith(b"\xef\xbb\xbf")
    csv_rows = list(csv.DictReader(io.StringIO(exp_csv.content.decode("utf-8-sig"))))
    assert len(csv_rows) == 1
    assert csv_rows[0]["scene_id"] == scene1["id"]
    assert csv_rows[0]["note"] == "Яблоки и банан на кухне"
    assert csv_rows[0]["total_kcal"] == "141.0"

    exp_json = api_client.get("/api/export?format=json")
    assert exp_json.status_code == 200
    payload_json = json.loads(exp_json.content.decode("utf-8"))
    assert payload_json["app_name"] == "FruitLens"
    assert payload_json["records_count"] == 2

    # 7. Delete scene1 and verify SQLite + image file removed
    saved_file = temp_paths.storage_images_dir / f"{scene1['id']}.jpg"
    assert saved_file.exists()
    del_resp = api_client.delete(f"/api/scenes/{scene1['id']}")
    assert del_resp.status_code == 204
    assert not saved_file.exists()
    assert api_client.get(f"/api/scenes/{scene1['id']}").status_code == 404


def test_dependency_override_supported(temp_paths: ProjectPaths, fake_detector) -> None:
    app = create_app(paths=temp_paths, detector=fake_detector)
    with TestClient(app) as client:
        custom_service: SceneService = app.state.scene_service
        app.dependency_overrides[get_scene_service] = lambda: custom_service
        resp = client.get("/api/health")
        assert resp.status_code == 200
        app.dependency_overrides.clear()


def test_deterministic_diet_recommendation_branches(api_client: TestClient) -> None:
    empty_diary = api_client.get("/api/diary/today").json()
    assert empty_diary["scenes_count"] == 0
    assert "Сегодня приёмов пищи ещё не было" in empty_diary["recommendation"]

    assert "витамина C" in build_diet_recommendation(
        1, vitamin_c_mg=20.0, potassium_mg=500.0, fiber_g=5.0
    )
    assert "добавьте 1 банан" in build_diet_recommendation(
        1, vitamin_c_mg=70.0, potassium_mg=500.0, fiber_g=5.0
    )
    assert "клетчатки" in build_diet_recommendation(
        1, vitamin_c_mg=70.0, potassium_mg=2000.0, fiber_g=5.0
    )
    assert "Отличный витаминный баланс" in build_diet_recommendation(
        1, vitamin_c_mg=75.0, potassium_mg=2000.0, fiber_g=15.0
    )


def test_debug_batch_analyze_and_labeled_yolo_coco_evaluation(api_client: TestClient) -> None:
    pos_bytes = _encode_image(200, 200, fmt="JPEG", color=(220, 60, 40))
    neg_bytes = _encode_image(160, 160, fmt="PNG", color=(0, 0, 0))

    # 1. Batch predict over multiple images
    batch_resp = api_client.post(
        "/api/debug/batch",
        files=[
            ("files", ("pos_mix.jpg", pos_bytes, "image/jpeg")),
            ("files", ("neg_empty.png", neg_bytes, "image/png")),
        ],
        data={"conf": "0.50"},
    )
    assert batch_resp.status_code == 200
    b = batch_resp.json()
    assert b["total_images"] == 2
    assert b["empty_images"] == 1
    assert b["total_objects"] == 2
    assert b["counts"]["apple"] == 1
    assert b["counts"]["banana"] == 1
    assert api_client.get(b["items"][0]["preview_url"]).status_code == 200

    # 2. Labeled evaluation with YOLO .txt matching FakeDetector's boxes + unlabeled negative
    # FakeDetector emits: apple [10, 10, 90, 90], banana [20, 15, 100, 85] on 200x200
    yolo_txt = (
        b"0 0.250000 0.250000 0.400000 0.400000\n"
        b"1 0.300000 0.250000 0.400000 0.350000\n"
    )
    eval_yolo_resp = api_client.post(
        "/api/debug/evaluate",
        files=[
            ("files", ("pos_mix.jpg", pos_bytes, "image/jpeg")),
            ("files", ("pos_mix.txt", yolo_txt, "text/plain")),
            ("files", ("neg_empty.png", neg_bytes, "image/png")),
        ],
        data={"conf": "0.40", "iou": "0.50", "treat_unlabeled_as_empty": "true"},
    )
    assert eval_yolo_resp.status_code == 200
    ey = eval_yolo_resp.json()
    assert ey["evaluated_images"] == 2
    assert ey["labeled_images"] == 1
    assert ey["unlabeled_as_empty_count"] == 1
    assert ey["mAP50"] == 1.0
    assert ey["empty_scene_clean_rate"] == 1.0
    assert ey["mae_total"] == 0.0
    assert ey["per_class"]["apple"]["tp"] == 1
    assert ey["per_class"]["banana"]["tp"] == 1
    assert ey["items"][0]["tp"] == 2 and ey["items"][0]["fp"] == 0 and ey["items"][0]["fn"] == 0

    # 3. Labeled evaluation with COCO JSON
    coco_payload = {
        "categories": [
            {"id": 1, "name": "apple"},
            {"id": 2, "name": "banana"},
            {"id": 3, "name": "pear"},
            {"id": 4, "name": "orange"},
        ],
        "images": [
            {"id": 1, "file_name": "pos_mix.jpg", "width": 200, "height": 200},
            {"id": 2, "file_name": "neg_empty.png", "width": 160, "height": 160},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 80.0, 80.0]},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [20.0, 15.0, 80.0, 70.0]},
        ],
    }
    eval_coco_resp = api_client.post(
        "/api/debug/evaluate",
        files=[
            ("files", ("pos_mix.jpg", pos_bytes, "image/jpeg")),
            ("files", ("neg_empty.png", neg_bytes, "image/png")),
            (
                "files",
                (
                    "_annotations.coco.json",
                    json.dumps(coco_payload).encode("utf-8"),
                    "application/json",
                ),
            ),
        ],
        data={"conf": "0.40", "iou": "0.50", "treat_unlabeled_as_empty": "false"},
    )
    assert eval_coco_resp.status_code == 200
    ec = eval_coco_resp.json()
    assert ec["labeled_images"] == 2
    assert ec["mAP50"] == 1.0
    assert ec["empty_scene_clean_rate"] == 1.0
