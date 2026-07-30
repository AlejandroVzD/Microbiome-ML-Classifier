# Microbiome ML Classifier — Predicting Colorectal Cancer from the Gut Microbiome

A machine-learning pipeline that predicts whether a sample is **Healthy** or
**Tumor** from its 16S microbiome profile, and — just as importantly — explains
*which microbes* drive the prediction.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

> Public demonstration on `kostic_crc` (Kostic et al., 2012). No private data.

---

## Descriptive vs. predictive

A standard 16S analysis is **descriptive**: tests such as LEfSe and DESeq2 tell
us *which* taxa differ between groups. This project asks the **predictive**
question instead: are those differences strong enough to classify an unseen
sample — and which taxa does the model rely on?

The payoff is a cross-check between two independent approaches. If the
classifier works, its most important genera should coincide with the biomarkers
found by differential abundance. Reaching the same biology through a descriptive
and a predictive method makes the conclusion far more convincing than either
alone. (The descriptive half lives in a companion repo:
[16S-microbiome-analysis](https://github.com/AlejandroVzD/16S-microbiome-analysis).)

---

## How it works

The design is shaped by one fact about microbiome data: there are **many more
taxa than samples** (p ≫ n), which makes overfitting the main enemy. Every
choice below addresses that.

1. **Preprocessing (leakage-safe).** A prevalence filter drops rare taxa and
   total-sum scaling converts counts to relative abundance. Both live *inside*
   a scikit-learn `Pipeline`, so they are learned from the training fold only —
   the test fold never influences preprocessing.
2. **Honest evaluation.** Performance is measured with **stratified 5-fold
   cross-validation**, reported with its spread across folds. Out-of-fold
   predictions (each sample scored by a model that never saw it) are used for
   the ROC curve and confusion matrix.
3. **Model — Random Forest.** Chosen because it tolerates p ≫ n, captures
   interactions between taxa, and assumes no particular distribution — exactly
   the conditions amplicon data present. Hundreds of decorrelated trees vote,
   so individual errors cancel out.
4. **Interpretation.** The model is not a black box: feature importances rank
   the genera it used, and the top ones are compared against genera repeatedly
   reported as tumor-enriched in the literature.

---

## Results

The pipeline produces three figures (in `figures/`) from the cross-validated
predictions:

**ROC curve** — discrimination between tumor and healthy, with the 5-fold CV AUC.

![ROC curve](figures/roc_curve.png)

**Confusion matrix** — out-of-fold predictions vs. true labels.

![Confusion matrix](figures/confusion_matrix.png)

**Feature importance** — the most predictive genera, with known CRC tumor
biomarkers highlighted in red.

![Feature importance](figures/feature_importance.png)

On the `kostic_crc` data the model reaches a **5-fold cross-validated ROC-AUC of
0.69 (± 0.08)** — modest but clearly above chance, and consistent with the
literature: the gut microbiome carries a real but partial signal for colorectal
cancer, not a perfect diagnostic. The confusion matrix is balanced (it does not
collapse to predicting a single class), matching that AUC.

The most predictive genus is *Fusobacterium*, and the top ranks also recover
*Campylobacter*, *Streptococcus* and *Leptotrichia* — the same tumor-enriched
taxa flagged by the differential-abundance analysis in the companion
[16S repo](https://github.com/AlejandroVzD/16S-microbiome-analysis). The same
biology reached by a descriptive and a predictive method.

Notably, the model draws signal from **both directions**: alongside
tumor-enriched pathogens, a top predictor is *Faecalibacterium*, a protective
butyrate producer that is *depleted* in tumor tissue. Feature importance flags
discriminative taxa in either group — not only tumor markers — which is exactly
how the biology works.

---

## Honest limitations

Stated up front, because a model is only as trustworthy as its caveats:

- **Importance is not causation.** A genus being predictive is an *association*,
  consistent with the literature — not evidence that it causes disease.
- **Small sample size.** With ~180 samples, estimates carry real uncertainty;
  the fold-to-fold spread is reported rather than hidden.
- **Impurity importance is biased** toward abundant / high-variance taxa in
  compositional data. Relative-abundance scaling mitigates this; permutation
  importance is a more robust follow-up.

---

## Reproduce it

```bash
pip install -r requirements.txt
```

```r
# 1) export the public data from R (writes data/*.csv)
source("00_export_data.R")
```

```bash
# 2) train, evaluate and generate the figures
python ml_microbiome_classifier.py
```

---

## Repository structure

```
microbiome-ml-classifier/
├── README.md
├── LICENSE
├── requirements.txt
├── 00_export_data.R              # kostic_crc -> data/*.csv
├── ml_microbiome_classifier.py   # preprocessing, CV, model, figures
├── data/                         # exported CSVs (created by step 1)
└── figures/
    ├── roc_curve.png
    ├── confusion_matrix.png
    └── feature_importance.png
```

---

## Tech stack

**Python** · scikit-learn · pandas · NumPy · matplotlib — with the data export in
**R** (phyloseq, microbiomeMarker).

Random Forest · stratified cross-validation · leakage-safe pipelines ·
model interpretation.
