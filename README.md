# AI Resume Screening System — v3.0

An intelligent resume screening system with ML-powered candidate ranking, career trajectory analysis, side-by-side comparison, and AI-powered explanation & coaching.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn pypdf pdfplumber
# Optional for OCR support:
pip install pytesseract pillow pymupdf
```

### 2. Run the Pipeline (first time only)
```bash
python preprocess.py   # Clean data
python ml_model.py     # Train classifier
python trajectory.py   # Score all resumes
```

### 3. Launch the App
```bash
streamlit run app.py
```

Open your browser: **http://localhost:8501**

---

## What's New in v3.0

| Fix / Feature | Details |
|---|---|
| **R Language Bug Fixed** | Removed false-positive matches; now uses word-boundary detection — "HR manager" no longer triggers "R language" |
| **AI Explainer Tab** | Plain-language fit explanation, resume coaching advice, and bias audit |
| **Resume Coaching** | Tells candidates exactly which skills to add and how to restructure their CV |
| **Bias Audit Report** | Documents system fairness properties and gives EU AI Act compliance guidance |
| **Cleaner UI** | Removed emoji overload from section titles for a professional appearance |

---

## Tabs

| Tab | Purpose |
|---|---|
| Screen Resume | Evaluate one candidate (paste text, PDF, or ZIP batch) |
| Rank Candidates | Sort the full dataset or uploaded resumes |
| Compare | Side-by-side comparison of 2–4 candidates |
| Model Performance | Accuracy metrics, ablation study, weight experiment |
| Social Profiles | GitHub + LinkedIn intelligence |
| AI Explainer | Fit explanation, resume coaching, bias audit |
| Future Roadmap | Planned improvements with effort estimates |

---

## Scoring System

```
Fused Score = α × Similarity + β × Trajectory + Coverage Bonus (up to +5%)
Default: α=0.6, β=0.4
```

| Score | Label |
|---|---|
| ≥ 15% | Strong Fit |
| 8–15% | Moderate Fit |
| < 8% | Weak Fit |

---

## Project Structure

```
AI_Resume_Screening_System_v3/
├── app.py                  # Main Streamlit application (v3.0)
├── preprocess.py           # Text preprocessing pipeline
├── ml_model.py             # ML model training
├── trajectory.py           # Career trajectory scoring
├── create_dataset.py       # Dataset creation utilities
├── social_media_analyzer.py# GitHub + LinkedIn analysis
├── setup.py                # Dependency installer
├── Resume.csv              # Main dataset (2,484 resumes)
├── data/
│   ├── clean_resumes.csv
│   ├── clean_jobs.csv
│   ├── similarity_scores.csv
│   ├── final_scores.csv
│   ├── ablation_results.csv
│   └── model_results.csv
└── models/
    ├── tfidf_vectorizer.pkl
    ├── classifier.pkl
    └── label_encoder.pkl
```
