================================================================
   AI RESUME SCREENING SYSTEM — v3.0
   ML-powered resume screening with AI coaching & ranking
================================================================

A Streamlit web app that uses Machine Learning to screen resumes,
rank candidates, and provide AI-powered career coaching advice.

----------------------------------------------------------------
FEATURES
----------------------------------------------------------------

 - Resume Screening     : Paste text, upload PDF, or batch ZIP
 - Candidate Ranking    : Sort and filter from a full dataset
 - Side-by-Side Compare : Compare 2–4 candidates at once
 - AI Explainer         : Plain-language fit explanation & coaching
 - Resume Coaching      : Tells candidates which skills to add
 - Social Profile Check : GitHub + LinkedIn compatibility scoring
 - Bias Audit Report    : EU AI Act compliance guidance
 - Model Performance    : Accuracy metrics & ablation study
 - Smart Scoring        : Fused ML similarity + career trajectory

Scoring Formula:
  Final Score = 0.6 x Similarity + 0.4 x Trajectory + Coverage Bonus

----------------------------------------------------------------
PROJECT STRUCTURE
----------------------------------------------------------------

AI_Resume_Screening_System/
 ├── app.py                    # Main Streamlit app
 ├── preprocess_v2.py          # Text cleaning pipeline
 ├── ml_model_v2.py            # ML model training
 ├── trajectory.py             # Career trajectory scoring
 ├── social_media_analyzer.py  # GitHub & LinkedIn analysis
 ├── create_dataset.py         # Dataset utilities
 ├── setup.py                  # Auto-installs all dependencies
 ├── Resume.csv                # Dataset (2,484 resumes)
 ├── data/                     # Processed CSVs & results
 └── models/                   # Trained ML model files (.pkl)

----------------------------------------------------------------
SETUP & INSTALLATION
----------------------------------------------------------------

STEP 1 — Clone the repository
  git clone https://github.com/your-username/AI_Resume_Screening_System.git
  cd AI_Resume_Screening_System

STEP 2 — Install all dependencies (run once)
  python setup.py

  Or install manually:
  pip install streamlit pandas numpy scikit-learn nltk spacy
  pip install pypdf pdfplumber PyMuPDF matplotlib seaborn openpyxl
  python -m spacy download en_core_web_sm

  Optional (for OCR / scanned PDF support):
  pip install pytesseract pillow

STEP 3 — Prepare the data (run once, first time only)
  python preprocess_v2.py      # Clean and prepare resume data
  python ml_model_v2.py        # Train the ML classifier
  python trajectory.py         # Generate career trajectory scores

STEP 4 — Launch the app
  streamlit run app.py

  Then open your browser at: http://localhost:8501

----------------------------------------------------------------
REQUIREMENTS
----------------------------------------------------------------

  Python  : 3.8 or higher
  RAM     : 4 GB minimum recommended
  OS      : Windows / macOS / Linux

----------------------------------------------------------------
TECH STACK
----------------------------------------------------------------

  Frontend  : Streamlit
  ML Model  : Scikit-learn (TF-IDF + Classifier)
  NLP       : spaCy, NLTK
  PDF Parse : pypdf, pdfplumber, PyMuPDF
  Data      : Pandas, NumPy
  Visuals   : Matplotlib, Seaborn

----------------------------------------------------------------
QUICK USAGE
----------------------------------------------------------------

1. Open the app in your browser (http://localhost:8501)
2. Go to the "Screen Resume" tab
3. Paste a job description
4. Upload or paste a resume (PDF, text, or ZIP batch)
5. Click "Screen" to get the fit score, explanation, and coaching

----------------------------------------------------------------
LICENSE
----------------------------------------------------------------

This project is open source. Feel free to use, modify, and
distribute with attribution.

================================================================
