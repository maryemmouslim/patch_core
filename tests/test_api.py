"""Tests de l'API (étape 8) avec un faux détecteur : pas de réseau à charger."""
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from lightshift import load_config


class FakeDetector:
    category, calibration_size = "fake", 0

    def __init__(self):
        self.cfg = load_config()
        self.b3_threshold = {"vanilla": None, "proposee": None}
        self.stats = {"predictions": 0, "defauts": 0, "latences_ms": [5.0]}

    def threshold(self, method):
        return self.b3_threshold[method] or 1.0

    def predict(self, images, method="proposee", maps=True):
        score = float(images[0].mean()) * 4            # image claire -> score élevé
        self.stats["predictions"] += 1
        return np.array([score]), np.array([score > self.threshold(method)]), np.zeros((1, 224, 224)), self.threshold(method)

    def calibrate(self, images):
        if len(images) < 9:
            raise ValueError("Il faut au moins 9 images")
        self.b3_threshold = {"vanilla": 3.5, "proposee": 3.5}
        self.calibration_size = len(images)
        return {"n": len(images), "alpha": 0.1, "seuils": self.b3_threshold}

    def reset_calibration(self):
        self.b3_threshold = {"vanilla": None, "proposee": None}


def png(value):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (value,) * 3).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_predict_calibrate_metrics():
    client = TestClient(create_app(FakeDetector))
    assert client.get("/health").json()["status"] == "ok"

    r = client.post("/predict", files={"image": ("a.png", png(200), "image/png")}).json()
    assert r["defaut"] and r["seuil_type"] == "source" and r["carte_png_base64"]

    too_few = client.post("/calibrate", files=[("images", (f"{i}.png", png(200), "image/png")) for i in range(5)])
    assert too_few.status_code == 422                 # B3 impossible avec moins de 9 images

    ok = client.post("/calibrate", files=[("images", (f"{i}.png", png(200), "image/png")) for i in range(20)])
    assert ok.json()["n"] == 20
    r = client.post("/predict", files={"image": ("a.png", png(200), "image/png")}).json()
    assert not r["defaut"] and r["seuil_type"] == "B3"   # le seuil a suivi le nouvel éclairage

    assert "lightshift_predictions_total 2" in client.get("/metrics").text


def test_unreadable_image_is_rejected():
    client = TestClient(create_app(FakeDetector))
    assert client.post("/predict", files={"image": ("a.png", b"pas une image", "image/png")}).status_code == 400
