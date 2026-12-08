"""Application web de démonstration (étape 8).

    streamlit run app/app.py

Choisir une catégorie et un éclairage : comparaison côte à côte de PatchCore (seuil d'origine) et de la méthode
proposée (B2 normalisation d'instance + B3 seuil recalculé sur n images normales du nouvel éclairage), et vue de
la dérive des scores sur tout le test.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from lightshift import load_config
from lightshift.decalages import GEOMETRIC, PHOTOMETRIC, apply_shift
from lightshift.donnees import load_image, load_split
from lightshift.metriques import conformal_threshold, f1_at, false_positive_rate, image_auroc
from lightshift.service import Detector, heatmap_png

COLORS = {"normales": "#257de0", "défauts": "#f47230"}
NAMES = {"vanilla": "PatchCore (seuil d'origine)", "proposee": "Méthode proposée (B2 + B3)"}
cfg = load_config()
st.set_page_config(page_title="LightShift-PatchCore", layout="wide")


@st.cache_resource(show_spinner="Construction de la banque (quelques minutes la première fois)...")
def detector(category):
    return Detector(category, coreset=cfg["main_coreset"])


@st.cache_data(show_spinner=False)
def dataset(category):
    split = load_split(cfg["split_file"])
    sub = split[split.category == category]
    load = lambda paths: [load_image(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in paths]
    test = sub[sub.lot == "test"]
    return load(test.path), test.label.to_numpy(), test.defect.tolist(), load(sub[sub.lot == "calib"].path)


@st.cache_data(show_spinner="Scores de tout le test sous cet éclairage...")
def evaluate(category, family, level, n_target):
    d = detector(category)
    test, labels, _, calib = dataset(category)
    shift = lambda ims: [apply_shift(im, family, level, seed=cfg["split_seed"]) for im in ims]
    test_emb = d.model.embed(shift(test))
    idx = np.random.default_rng(cfg["split_seed"]).choice(len(calib), n_target, replace=False)
    target_emb = d.model.embed(shift([calib[i] for i in idx]))
    out = {}
    for method in ("vanilla", "proposee"):
        scores = d._score(method, test_emb, maps=False)[0]
        threshold = (d.source_threshold[method] if method == "vanilla"
                     else conformal_threshold(d._score(method, target_emb, maps=False)[0], d.alpha))
        out[method] = {"scores": scores, "seuil": threshold, "auroc": image_auroc(labels, scores),
                       "fpr": false_positive_rate(labels, scores, threshold), "f1": f1_at(labels, scores, threshold)}
    return out


st.title("LightShift-PatchCore")
st.caption("Détection d'anomalies robuste aux changements d'éclairage : alignement de statistiques (B2) "
           "et recalibration conforme du seuil (B3).")
with st.sidebar:
    category = st.selectbox("Catégorie", cfg["all_categories"], index=cfg["all_categories"].index("bottle"))
    family = st.selectbox("Changement d'éclairage", ["none", *PHOTOMETRIC, *GEOMETRIC],
                          format_func=lambda f: "aucun" if f == "none" else f)
    level = 0 if family == "none" else st.slider("Sévérité", 1, 5, 3)
    n_target = st.slider("Images normales du nouvel éclairage (B3)", 9, 50, cfg["n_target"])
    st.caption(f"α = {cfg['alpha']} : au plus {cfg['alpha']:.0%} de fausses alarmes visées.")

d = detector(category)
test, labels, defects, _ = dataset(category)
results = evaluate(category, family, level, n_target)
index = st.slider("Image du test", 0, len(test) - 1, int(np.argmax(labels)))
image = apply_shift(test[index], family, level, seed=cfg["split_seed"])
st.markdown(f"**Image {index}** : vérité terrain = **{'défaut (' + defects[index] + ')' if labels[index] else 'normale'}**")

cols = st.columns(4)
cols[0].image(test[index], caption="Éclairage d'origine", clamp=True)
cols[1].image(image, caption="Éclairage choisi", clamp=True)
emb = d.model.embed([image])
for col, method in zip(cols[2:], ("vanilla", "proposee")):
    score, heat = d._score(method, emb)
    threshold = results[method]["seuil"]
    decision = score[0] > threshold
    col.image(heatmap_png(image, heat[0], 2 * threshold), caption=NAMES[method])
    col.markdown(f"score **{score[0]:.2f}** / seuil {threshold:.2f} → "
                 f"{'🔴 **défaut**' if decision else '🟢 **normale**'}")

st.subheader("Dérive des scores sur tout le test")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, method in zip(axes, ("vanilla", "proposee")):
    r = results[method]
    bins = np.linspace(min(r["scores"].min(), r["seuil"]), max(r["scores"].max(), r["seuil"]), 30)
    for name, mask in (("normales", labels == 0), ("défauts", labels == 1)):
        ax.hist(r["scores"][mask], bins=bins, color=COLORS[name], alpha=0.7, label=name, edgecolor="white", lw=0.5)
    ax.axvline(r["seuil"], color="#191919", lw=2, ls="--")
    ax.text(r["seuil"], ax.get_ylim()[1] * 0.92, "  seuil", fontsize=9)
    ax.set_title(f"{NAMES[method]}\nAUROC {r['auroc']:.3f} · fausses alarmes {r['fpr']:.0%} · F1 {r['f1']:.2f}",
                 loc="left", fontsize=10)
    ax.set_xlabel("score d'anomalie")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
st.pyplot(fig)
st.caption("Sous un nouvel éclairage, tous les scores montent : le seuil d'origine déclare les pièces normales "
           "défectueuses. La méthode proposée corrige les caractéristiques (B2) et recalcule le seuil (B3).")
