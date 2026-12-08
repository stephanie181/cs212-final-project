"""
    Stephanie Rodriguez
    12/07/2026
    Used Claude.ai for debugging and tutoring

    Pytest tests for the Flask app.
"""

import io
from PIL import Image
from app import app, recycling_tips, class_names, get_tips


def test_every_class_has_a_tip():
    for name in class_names:
        assert name in recycling_tips


def test_home_page_loads():
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    assert b"Recycle Right" in response.data


def test_predict_accepts_a_photo():
    client = app.test_client()
    img = Image.new("RGB", (200, 200), "white")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    response = client.post(
        "/predict",
        data={"photo": (buffer, "test.png"), "note": ""},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200


def test_dirty_note_adds_clean_tip():
    tips = get_tips("plastic", "Greasy")
    assert tips[0].startswith("Clean it first")
