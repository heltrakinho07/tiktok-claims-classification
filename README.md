# TikTok Claims Classification

**English** | [Português](README.pt.md)

Independent, AI-assisted learning portfolio inspired by the Google Advanced Data Analytics Professional Certificate. This first milestone investigates video characteristics associated with **account verification status** using logistic regression; it does not classify claims or opinions yet.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter)

## Results

| Metric | Holdout result |
|---|---:|
| Clean observations | 19,084 |
| Test observations | 3,817 |
| Accuracy | 53.13% |
| Balanced accuracy | 66.05% |
| ROC AUC | 0.665 |
| Verified precision | 10.02% |
| Verified recall | 80.83% |

The model detects 194 of 240 verified cases, but flags 1,743 unverified cases as verified. Accuracy is lower than the 93.71% always-unverified baseline. Resampling is training-only and the holdout retains original prevalence.

## Project files

- [Jupyter notebook](notebooks/01_verification_logistic_regression.ipynb)
- [Reproducible Python analysis](src/verification_model.py)
- [Executive summary (English)](reports/executive_summary.en.md) · [Português](reports/executive_summary.pt.md)
- [Aggregate metrics and coefficients (JSON)](results/summary.json)
- [Data setup](data/README.md)

## Run locally

```bash
git clone https://github.com/heltrakinho07/tiktok-claims-classification.git
cd tiktok-claims-classification
python -m venv .venv
# Activate your virtual environment
pip install -r requirements.txt
# Place your authorized CSV in data/tiktok_dataset.csv
python src/verification_model.py
jupyter notebook notebooks/01_verification_logistic_regression.ipynb
```

## Roadmap

- [x] Verification-status logistic regression and holdout evaluation.
- [ ] Independent claims-vs-opinions classifier.
- [ ] Threshold/calibration experiments and creator-level validation.

## Attribution and limitations

Source: synthetic data created for the course and supplied by the learner. The dataset, individual transcripts and official course templates are deliberately excluded. This is exploratory independent portfolio work prepared with AI assistance, not an official course solution or deployed decision system. Verification is not proof of credibility.
