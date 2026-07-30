"""
ml_microbiome_classifier.py
Predicting colorectal cancer status from the gut microbiome (Random Forest)
-----------------------------------------------------------------------------
Question: given a sample's microbiome profile (which genera, and how much of
each), can we PREDICT whether the tissue is Healthy or Tumor?

This is the predictive counterpart to a descriptive 16S analysis. Where LEfSe /
DESeq2 tell us *which* taxa differ between groups, a classifier asks whether
those differences are strong enough to *predict* the group of an unseen sample
-- and then tells us which taxa it relied on. If the model works, its most
important taxa should line up with the biomarkers found by the differential
analysis: the same biology reached by two independent methods.

Data:  kostic_crc (Kostic et al., 2012, Genome Research 22:292-298), exported
       to CSV from the microbiomeMarker R package (see 00_export_data.R).
Design principles baked in:
  - many taxa, few samples (p >> n) -> prevalence filter + relative abundance
  - leakage-safe: every preprocessing step lives inside the Pipeline, so it is
    learned from the training fold only, never from the test fold
  - honest metric: stratified 5-fold cross-validation, reported with its spread
  - interpretable: feature importances, cross-checked against known biomarkers
"""

from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                             classification_report)

# --- config -----------------------------------------------------------------
DATA_DIR   = Path("data")
FIG_DIR    = Path("figures")
FEATURES   = DATA_DIR / "kostic_features.csv"     # samples x genera (counts)
METADATA   = DATA_DIR / "kostic_metadata.csv"     # sample_id, DIAGNOSIS
POSITIVE   = "Tumor"                              # the class we call "1"
N_TREES    = 500
N_SPLITS   = 5
SEED       = 42
RED, BLUE  = "#BC3C29", "#0072B5"                 # NEJM palette (matches the 16S repo)

# CRC genera repeatedly reported as tumor-enriched in the literature.
# Used only to sanity-check the model's feature importances -- never for training.
KNOWN_TUMOR_BIOMARKERS = {
    "Fusobacterium", "Leptotrichia", "Campylobacter", "Peptostreptococcus",
    "Streptococcus", "Porphyromonas", "Gemella", "Parvimonas",
}

FIG_DIR.mkdir(exist_ok=True)


# --- custom transformer: prevalence filter ----------------------------------
class PrevalenceFilter(BaseEstimator, TransformerMixin):
    """Keep only taxa present (count > 0) in at least `min_prevalence` of samples.

    Fitted on the training fold only, so the choice of taxa never sees the test
    fold -- this is the leakage guard. Stores a boolean mask so the surviving
    taxa can be mapped back to their names after fitting.
    """
    def __init__(self, min_prevalence=0.10):
        self.min_prevalence = min_prevalence

    def fit(self, X, y=None):
        X = np.asarray(X)
        prevalence = (X > 0).mean(axis=0)
        self.mask_ = prevalence >= self.min_prevalence
        if self.mask_.sum() == 0:            # safety: never drop everything
            self.mask_ = prevalence >= 0
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.mask_]


def to_relative_abundance(X):
    """Row-normalise each sample to sum to 1 (total-sum scaling).

    Row-wise, so it uses no information across samples -- but keeping it in the
    Pipeline anyway keeps the whole preprocessing reproducible and leakage-free.
    """
    X = np.asarray(X, dtype=float)
    totals = X.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return X / totals


# --- load & prepare data ----------------------------------------------------
def load_data():
    feat = pd.read_csv(FEATURES, index_col=0)
    meta = pd.read_csv(METADATA)
    meta = meta.set_index(meta.columns[0])          # first col = sample id
    label_col = "DIAGNOSIS" if "DIAGNOSIS" in meta.columns else meta.columns[0]

    # align samples present in both tables, keep only the two classes of interest
    meta = meta[meta[label_col].isin(["Healthy", "Tumor"])]
    common = feat.index.intersection(meta.index)
    feat, meta = feat.loc[common], meta.loc[common]

    X = feat.values.astype(float)
    y = (meta[label_col].values == POSITIVE).astype(int)
    taxa = feat.columns.to_numpy()
    print(f"Loaded {X.shape[0]} samples x {X.shape[1]} taxa "
          f"| Tumor={int(y.sum())}, Healthy={int((y == 0).sum())}")
    return X, y, taxa


# --- model ------------------------------------------------------------------
def build_pipeline():
    return Pipeline([
        ("prevalence", PrevalenceFilter(min_prevalence=0.10)),
        ("relabund",   FunctionTransformer(to_relative_abundance)),
        ("rf",         RandomForestClassifier(
                           n_estimators=N_TREES, class_weight="balanced",
                           random_state=SEED, n_jobs=-1)),
    ])


# --- evaluation (honest, cross-validated) -----------------------------------
def evaluate(pipe, X, y):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    cv = cross_validate(pipe, X, y, cv=skf,
                        scoring=["roc_auc", "accuracy", "f1"])
    print("\nCross-validated performance (mean +/- sd across folds):")
    for m in ["roc_auc", "accuracy", "f1"]:
        s = cv[f"test_{m}"]
        print(f"  {m:8s}: {s.mean():.3f} +/- {s.std():.3f}")

    # out-of-fold predictions: every sample predicted by a model that never saw it
    proba = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba")[:, 1]
    pred  = (proba >= 0.5).astype(int)
    print("\nOut-of-fold classification report:")
    print(classification_report(y, pred, target_names=["Healthy", "Tumor"]))
    return proba, pred, cv["test_roc_auc"]


# --- plots ------------------------------------------------------------------
def plot_roc(y, proba, auc_folds):
    fpr, tpr, _ = roc_curve(y, proba)
    auc = roc_auc_score(y, proba)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color=RED, lw=2.5,
            label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="Chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC — Tumor vs Healthy\n5-fold CV AUC "
                 f"{auc_folds.mean():.3f} +/- {auc_folds.std():.3f}")
    ax.legend(loc="lower right"); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(FIG_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)


def plot_confusion(y, pred):
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["Healthy", "Tumor"])
    ax.set_yticks([0, 1], ["Healthy", "Tumor"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (out-of-fold)")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def feature_importance(pipe, X, y, taxa, top_n=20):
    # Fit on all data ONCE, only to read importances (not to score performance).
    pipe.fit(X, y)
    kept = taxa[pipe.named_steps["prevalence"].mask_]
    imp  = pipe.named_steps["rf"].feature_importances_
    order = np.argsort(imp)[::-1][:top_n]
    top_taxa, top_imp = kept[order], imp[order]

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = [RED if str(t).split(".")[0] in KNOWN_TUMOR_BIOMARKERS else BLUE
              for t in top_taxa]
    ax.barh(range(len(top_taxa)), top_imp[::-1], color=colors[::-1])
    ax.set_yticks(range(len(top_taxa)), [str(t) for t in top_taxa[::-1]])
    ax.set_xlabel("Random Forest importance (impurity decrease)")
    ax.set_title(f"Top {top_n} predictive genera\n"
                 "(red = known CRC tumor biomarker)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # narrative payoff: overlap with the descriptive biomarkers
    hits = [str(t) for t in top_taxa
            if str(t).split(".")[0] in KNOWN_TUMOR_BIOMARKERS]
    print(f"\nKnown CRC biomarkers recovered in the top {top_n} predictors: "
          f"{hits if hits else 'none'}")
    return top_taxa


# --- main -------------------------------------------------------------------
def main():
    X, y, taxa = load_data()
    pipe = build_pipeline()
    proba, pred, auc_folds = evaluate(pipe, X, y)
    plot_roc(y, proba, auc_folds)
    plot_confusion(y, pred)
    feature_importance(pipe, X, y, taxa)
    print("\nDone. Figures saved to figures/ (roc_curve, confusion_matrix, "
          "feature_importance).")


if __name__ == "__main__":
    main()
