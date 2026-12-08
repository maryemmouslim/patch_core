"""Suivi des expériences avec MLflow (journal d'expériences) : paramètres, métriques et fichiers de résultats.

Les runs sont rangés dans mlruns/ (non versionné). Pour les consulter :
    MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri mlruns
Si MLflow n'est pas installé ou échoue, le suivi est simplement ignoré : il ne doit jamais arrêter une expérience.
"""
import os

from . import ROOT


def log_run(name: str, params: dict, metrics: dict, artifacts=()):
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")   # MLflow 3.x : stockage fichier en « maintenance »
    try:
        import mlflow
        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        mlflow.set_experiment("LightShift-PatchCore")
        with mlflow.start_run(run_name=name):
            mlflow.log_params(params)
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for path in artifacts:
                mlflow.log_artifact(str(path))
    except ImportError:
        print("(MLflow non installé : run non journalisé)")
    except Exception as e:
        print(f"(MLflow : run non journalisé, {type(e).__name__}: {e})")
