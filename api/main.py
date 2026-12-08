"""API FastAPI de LightShift-PatchCore.

    uvicorn api.main:app --port 8000          # catégorie : variable LIGHTSHIFT_CATEGORY (défaut bottle)

  GET  /health      état du service
  POST /predict     une image -> score, décision, carte de chaleur (PNG en base64) ; ?methode=vanilla|proposee
  POST /calibrate   n images normales du NOUVEL éclairage -> nouveau seuil B3 (n >= 9 pour α = 0,1)
  POST /reset       revenir au seuil source
  GET  /metrics     compteurs et latences, format texte Prometheus
"""
import base64
import os
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse

from lightshift.service import METHODS, heatmap_png, read_image


def create_app(detector_factory) -> FastAPI:
    app = FastAPI(title="LightShift-PatchCore", version="1.0")
    state = {}

    def detector():
        if "detector" not in state:                 # construit au premier appel (quelques minutes la 1re fois)
            state["detector"] = detector_factory()
        return state["detector"]

    @app.get("/health")
    def health():
        ready = "detector" in state
        d = state.get("detector")
        return {"status": "ok", "pret": ready, "categorie": getattr(d, "category", None),
                "calibration_b3": getattr(d, "calibration_size", 0)}

    @app.post("/predict")
    async def predict(image: UploadFile = File(...), methode: Literal["vanilla", "proposee"] = Query("proposee")):
        d = detector()
        try:
            array = read_image(await image.read(), d.cfg)
        except Exception as e:
            raise HTTPException(400, f"Image illisible : {e}")
        scores, decisions, heat, threshold = d.predict([array], methode)
        png = heatmap_png(array, heat[0], vmax=2 * threshold if np.isfinite(threshold) else heat[0].max())
        return {"methode": methode, "score": float(scores[0]), "seuil": float(threshold),
                "seuil_type": "B3" if d.b3_threshold[methode] is not None else "source",
                "defaut": bool(decisions[0]), "carte_png_base64": base64.b64encode(png).decode()}

    @app.post("/calibrate")
    async def calibrate(images: list[UploadFile] = File(...)):
        d = detector()
        arrays = [read_image(await f.read(), d.cfg) for f in images]
        try:
            return d.calibrate(arrays)
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/reset")
    def reset():
        detector().reset_calibration()
        return {"seuil": "source"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        d = state.get("detector")
        if d is None:
            return "lightshift_ready 0\n"
        lat = np.array(d.stats["latences_ms"] or [0.0])
        lines = ["lightshift_ready 1",
                 f"lightshift_predictions_total {d.stats['predictions']}",
                 f"lightshift_defects_total {d.stats['defauts']}",
                 f'lightshift_latency_ms{{quantile="0.5"}} {np.percentile(lat, 50):.2f}',
                 f'lightshift_latency_ms{{quantile="0.95"}} {np.percentile(lat, 95):.2f}',
                 f"lightshift_calibration_images {d.calibration_size}"]
        lines += [f'lightshift_threshold{{methode="{m}"}} {d.threshold(m):.6f}' for m in METHODS]
        return "\n".join(lines) + "\n"

    return app


def _default_detector():
    from lightshift.service import Detector
    return Detector(os.environ.get("LIGHTSHIFT_CATEGORY", "bottle"), float(os.environ.get("LIGHTSHIFT_CORESET", 0.01)))


app = create_app(_default_detector)
