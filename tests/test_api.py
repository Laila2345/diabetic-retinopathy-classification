import base64

import pytest
from fastapi.testclient import TestClient

from api import main
from retina.predict import Predictor

from .conftest import png_bytes


@pytest.fixture
def client(small_model_path, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(small_model_path))
    monkeypatch.setenv("HISTORY_DB", str(tmp_path / "history.db"))
    main.get_predictor.cache_clear()
    yield TestClient(main.app)
    main.get_predictor.cache_clear()


def test_health_and_classes(client):
    assert client.get("/health").json() == {"status": "ok", "model_available": True}
    assert [c["class"] for c in client.get("/classes").json()["classes"]][0] == "No_DR"


def test_predict_returns_5_probabilities(client):
    response = client.post("/predict", files={"file": ("eye.png", png_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert len(body["probabilities"]) == 5
    assert abs(sum(p["probability"] for p in body["probabilities"]) - 1) < 1e-4
    assert body["prediction"] == body["probabilities"][0]
    assert "ophtalmologue" in body["disclaimer"]


def test_predict_with_gradcam(client):
    response = client.post("/predict?gradcam=true", files={"file": ("eye.png", png_bytes(100), "image/png")})
    image = base64.b64decode(response.json()["gradcam_png_base64"])
    assert image.startswith(b"\x89PNG")


def test_invalid_image_is_rejected(client):
    response = client.post("/predict", files={"file": ("eye.png", b"not an image", "image/png")})
    assert response.status_code == 400


def test_missing_model_gives_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.keras"))
    monkeypatch.setenv("HISTORY_DB", str(tmp_path / "history.db"))
    monkeypatch.delenv("MODEL_URL", raising=False)
    main.get_predictor.cache_clear()
    response = TestClient(main.app).post("/predict", files={"file": ("eye.png", png_bytes(), "image/png")})
    assert response.status_code == 503
    main.get_predictor.cache_clear()


def test_gradcam_keeps_image_size(small_model_path):
    from retina.predict import load_image

    image = load_image(png_bytes(90))
    assert Predictor(small_model_path).gradcam(image).size == (90, 90)


def test_predictions_are_recorded_in_history(client):
    first = client.post("/predict", files={"file": ("left.png", png_bytes(), "image/png")}).json()
    client.post("/predict?save=false", files={"file": ("skip.png", png_bytes(), "image/png")})
    body = client.get("/history").json()
    assert body["stats"]["total"] == 1
    assert body["analyses"][0]["filename"] == "left.png"
    assert body["analyses"][0]["id"] == first["history_id"]
    assert client.delete(f"/history/{first['history_id']}").status_code == 200
    assert client.delete(f"/history/{first['history_id']}").status_code == 404
    assert client.get("/history").json()["stats"]["total"] == 0
