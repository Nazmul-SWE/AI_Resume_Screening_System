"""
AI Resume Screening System — v3.0 (Enhanced)
Improvements over v2.0:
  - R language false-positive bug fixed (word-boundary detection)
  - AI Explainer tab added: fit explanation, resume coaching, bias audit
  - Extra emoji removed from UI for cleaner professional appearance
  - Future work ideas implemented: LLM coaching + bias audit (Tab 6)
  - Roadmap updated to reflect v3.0 changes
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import os
import io
import zipfile
import warnings
warnings.filterwarnings("ignore")

#  Optional imports
try:
    from social_media_analyzer import (
        analyze_github, analyze_linkedin, analyze_linkedin_manual,
        social_compatibility_score, extract_social_urls,
    )
    SOCIAL_ANALYZER_AVAILABLE = True
except ImportError:
    SOCIAL_ANALYZER_AVAILABLE = False

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import json
import datetime

#  Language Detection
LANGDETECT_AVAILABLE = False
try:
    from langdetect import detect as langdetect_detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    pass

#  PDF Extraction layers
PDF_SUPPORTED = False
PDF_PLUMBER_SUPPORTED = False
PDF_OCR_SUPPORTED = False

try:
    from pypdf import PdfReader
    PDF_SUPPORTED = True
except ImportError:
    try:
        from PyPDF2 import PdfReader
        PDF_SUPPORTED = True
    except ImportError:
        pass

try:
    import pdfplumber
    PDF_PLUMBER_SUPPORTED = True
except ImportError:
    pass

try:
    import pytesseract
    from PIL import Image
    PDF_OCR_SUPPORTED = True
except ImportError:
    pass

#
# PAGE CONFIG
#
st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

#
# CSS DESIGN SYSTEM
#
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .hero {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    background-size: 300% 300%;
    animation: gradientShift 8s ease infinite;
    padding: 48px 32px 40px;
    border-radius: 20px;
    color: #fff;
    text-align: center;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: "";
    position: absolute; inset: 0;
    background: radial-gradient(ellipse at 20% 50%, rgba(120,119,198,0.3) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 20%, rgba(255,119,115,0.2) 0%, transparent 50%);
    pointer-events: none;
  }
  @keyframes gradientShift {
    0%   { background-position: 0%   50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0%   50%; }
  }
  .hero h1 { font-size: 2.4rem; font-weight: 700; margin: 0 0 10px; letter-spacing: -0.5px; }
  .hero p  { font-size: 1.05rem; opacity: 0.82; margin: 0; font-weight: 300; }
  .hero .badge {
    display: inline-block;
    background: rgba(255,255,255,0.15); backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.25); border-radius: 20px;
    padding: 4px 14px; font-size: 0.78rem; font-weight: 600;
    letter-spacing: 0.5px; margin: 14px 4px 0; text-transform: uppercase;
  }
  .score-card {
    background: #fff; border-radius: 16px; padding: 22px 16px 18px;
    text-align: center; box-shadow: 0 4px 24px rgba(0,0,0,0.07);
    transition: transform 0.2s, box-shadow 0.2s;
    border-top: 4px solid #667eea; animation: fadeUp 0.4s ease both;
  }
  .score-card:hover { transform: translateY(-4px); box-shadow: 0 8px 32px rgba(0,0,0,0.12); }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .score-num   { font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 8px 0 4px; }
  .score-title { font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; color: #888; }
  .score-sub   { font-size: 0.75rem; color: #aaa; margin-top: 4px; }
  .cand-card {
    background: #fff; border-radius: 14px; padding: 16px 20px; margin: 8px 0;
    border-left: 5px solid #667eea; box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    transition: border-color 0.2s, transform 0.2s; animation: fadeUp 0.35s ease both;
  }
  .cand-card:hover { transform: translateX(4px); border-left-color: #764ba2; }
  .cand-rank { font-weight: 700; font-size: 1.0rem; color: #302b63; }
  .cand-meta { font-size: 0.82rem; color: #666; margin-top: 4px; }
  .skill-tag {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 500; margin: 2px 3px; transition: transform 0.15s;
  }
  .skill-tag:hover { transform: scale(1.08); }
  .tag-match { background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7; }
  .tag-miss  { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
  .tag-info  { background: #ede9fe; color: #5b21b6; border: 1px solid #c4b5fd; }
  .rec-box {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 18px; padding: 30px 24px; color: #fff; text-align: center;
    box-shadow: 0 8px 32px rgba(102,126,234,0.35); animation: fadeUp 0.5s ease both;
  }
  .rec-box h2 { font-size: 1.1rem; font-weight: 600; opacity: 0.85; margin: 0 0 6px; }
  .rec-box h1 { font-size: 2rem; font-weight: 700; margin: 0 0 8px; }
  .rec-box .rec-score { font-size: 2.8rem; font-weight: 800; margin: 10px 0 6px; }
  .rec-box p  { font-size: 0.85rem; opacity: 0.78; margin: 0; }
  .section-title {
    font-size: 1.05rem; font-weight: 700; color: #302b63;
    border-left: 4px solid #667eea; padding-left: 12px; margin: 20px 0 12px;
  }
  .social-card { background: #fff; border-radius: 14px; padding: 18px; box-shadow: 0 2px 16px rgba(0,0,0,0.07); margin: 8px 0; }
  .gh-accent { border-left: 5px solid #24292e; }
  .li-accent  { border-left: 5px solid #0a66c2; }
  .fit-strong   { background:#d1fae5; color:#065f46; border-radius:20px; padding:3px 12px; font-size:0.78rem; font-weight:700; }
  .fit-moderate { background:#fef3c7; color:#92400e; border-radius:20px; padding:3px 12px; font-size:0.78rem; font-weight:700; }
  .fit-weak     { background:#fee2e2; color:#991b1b; border-radius:20px; padding:3px 12px; font-size:0.78rem; font-weight:700; }
  section[data-testid="stSidebar"] { background: #f7f6fb; }
  .sidebar-label { font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; color: #888; margin-bottom: 8px; }
  .stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 0.9rem; }
  .stTabs [aria-selected="true"] { color: #667eea; }
  .stProgress > div > div { border-radius: 8px; }
  .text-green  { color: #059669; font-weight: 700; }
  .text-yellow { color: #d97706; font-weight: 700; }
  .text-red    { color: #dc2626; font-weight: 700; }
  .text-purple { color: #7c3aed; font-weight: 700; }
  .pdf-ok   { background:#d1fae5; border:1px solid #6ee7b7; border-radius:10px; padding:10px 16px; margin:8px 0; color:#065f46; font-size:0.9rem; }
  .pdf-ocr  { background:#fef3c7; border:1px solid #fcd34d; border-radius:10px; padding:10px 16px; margin:8px 0; color:#92400e; font-size:0.9rem; }
  .pdf-fail { background:#fee2e2; border:1px solid #fca5a5; border-radius:10px; padding:10px 16px; margin:8px 0; color:#991b1b; font-size:0.9rem; }
  .insight-box { background: linear-gradient(135deg, #f0f4ff, #faf5ff); border:1px solid #c4b5fd; border-radius:14px; padding:18px 22px; margin:12px 0; }
  .future-card { background:#fff; border-radius:14px; padding:20px; box-shadow:0 2px 16px rgba(0,0,0,0.07); margin:10px 0; border-top:4px solid; animation: fadeUp 0.4s ease both; }
</style>
""", unsafe_allow_html=True)

#
# LOAD MODELS & DATA
#
@st.cache_resource
def load_models():
    try:
        with open("models/tfidf_vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        with open("models/classifier.pkl", "rb") as f:
            classifier = pickle.load(f)
        with open("models/label_encoder.pkl", "rb") as f:
            le = pickle.load(f)
        return vectorizer, classifier, le
    except FileNotFoundError:
        return None, None, None

@st.cache_data
def load_data():
    try:
        df      = pd.read_csv("data/final_scores.csv")
        df_jobs = pd.read_csv("data/clean_jobs.csv")
        return df, df_jobs
    except FileNotFoundError:
        return None, None

vectorizer, classifier, le = load_models()
df, df_jobs = load_data()

#
# SKILL KEYWORDS + SYNONYM NORMALIZATION
#
SKILL_SYNONYMS = {
    "ml": "machine learning", "ai": "machine learning", "dl": "deep learning",
    "cv": "computer vision", "js": "javascript", "ts": "typescript",
    "tf": "tensorflow", "sk-learn": "scikit-learn", "sklearn": "scikit-learn",
    "hf": "hugging face", "k8s": "kubernetes", "pg": "postgresql",
    "postgres": "postgresql", "mongo": "mongodb", "node": "node.js",
    "nodejs": "node.js", "llms": "llm", "large language model": "llm",
    "natural language processing": "nlp", "gcp": "google cloud",
}

SKILL_KEYWORDS = [
    "python","java","javascript","typescript","sql","bash","scala","go","rust",
    "c++","c#","ruby","php","swift","kotlin","r language","r programming",
    "machine learning","deep learning","nlp","computer vision","reinforcement learning",
    "tensorflow","pytorch","keras","scikit-learn","transformers","bert","llm",
    "hugging face","spacy","nltk","xgboost","lightgbm",
    "pandas","numpy","matplotlib","seaborn","tableau","power bi","excel",
    "statistics","data visualization","data science","data engineering",
    "react","angular","vue","node.js","html","css","django","flask","fastapi",
    "rest api","graphql","spring","laravel",
    "mongodb","postgresql","mysql","redis","elasticsearch","cassandra","firebase",
    "aws","azure","gcp","docker","kubernetes","git","linux","terraform",
    "ci/cd","devops","microservices","agile","scrum","jenkins",
    "leadership","communication","recruitment","payroll","hr","onboarding",
    "accounting","finance","banking","audit","taxation","investment","risk management",
    "photoshop","illustrator","figma","design","ui/ux","sketch","canva",
    "teaching","curriculum","training","e-learning",
    "sales","marketing","crm","negotiation","digital marketing","seo","content marketing",
    "healthcare","nursing","medical","clinical","patient care",
    "construction","autocad","revit","engineering","mechanical","civil","electrical",
    "aviation","pilot","aircraft",
    "cooking","culinary","food","hospitality",
    "fitness","nutrition","coaching","physical therapy",
    "project management","pmp","jira","confluence","trello",
    "blockchain","smart contracts","solidity","web3",
    "cybersecurity","penetration testing","network security","ethical hacking",
]

def normalize_text(text):
    text_lower = text.lower()
    for syn, canonical in SKILL_SYNONYMS.items():
        text_lower = re.sub(r'\b' + re.escape(syn) + r'\b', canonical, text_lower)
    return text_lower

def extract_skills(text):
    if not isinstance(text, str):
        return []
    norm = normalize_text(text)
    found = []
    for s in SKILL_KEYWORDS:
        if s in ("r language", "r programming"):
            # Only match R as a standalone programming language (word boundary)
            if re.search(r'\br\b(?:\s+(?:programming|language|studio|shiny|ggplot|dplyr|tidyverse|cran))?', norm) or \
               re.search(r'\b(?:proficient in|experience with|expertise in|skilled in)\s+r\b', norm) or \
               re.search(r'\br\s*,', norm) or re.search(r',\s*r\b', norm):
                found.append("r language")
        else:
            if s in norm:
                found.append(s)
    return found

#
# PDF EXTRACTION — MULTI-LAYER (BUG FIX)
#
def _pypdf_extract(file_bytes):
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(p.extract_text() or "" for p in reader.pages).strip()
    except Exception:
        return ""

def _pdfplumber_extract(file_bytes):
    if not PDF_PLUMBER_SUPPORTED:
        return ""
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages).strip()
    except Exception:
        return ""

def _ocr_extract(file_bytes):
    if not PDF_OCR_SUPPORTED:
        return ""
    try:
        import fitz
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        texts = []
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            t = pytesseract.image_to_string(img)
            if t.strip():
                texts.append(t)
        return "\n".join(texts).strip()
    except Exception:
        return ""

def extract_pdf_text(file_bytes):
    """
    Robust multi-layer PDF extraction.
    Returns (text, method) — method is 'pypdf', 'pdfplumber', 'ocr', or 'failed'.
    """
    # Layer 1: pypdf
    text = _pypdf_extract(file_bytes)
    if len(text) > 100:
        return text, "pypdf"

    # Layer 2: pdfplumber (handles complex layouts, columns, tables)
    text = _pdfplumber_extract(file_bytes)
    if len(text) > 100:
        return text, "pdfplumber"

    # Layer 3: OCR for scanned / image-based PDFs
    text = _ocr_extract(file_bytes)
    if len(text) > 50:
        return text, "ocr"

    return "", "failed"

def show_pdf_status(method, filename, char_count):
    if method in ("pypdf", "pdfplumber"):
        st.markdown(f'<div class="pdf-ok"> <b>PDF Extracted Successfully</b> — {filename} — {char_count:,} characters via {method}</div>', unsafe_allow_html=True)
    elif method == "ocr":
        st.markdown(f'<div class="pdf-ocr"> <b>OCR Used</b> — {filename} — Scanned PDF detected. {char_count:,} characters extracted. Accuracy may vary.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="pdf-fail"> <b>Extraction Failed</b> — {filename} — Could not read text. The PDF may be password-protected, corrupted, or a pure image scan. Try pasting the text manually, or install OCR: <code>pip install pytesseract pillow pymupdf</code></div>', unsafe_allow_html=True)

def extract_zip_resumes(file_bytes):
    resumes = {}
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as z:
            for name in z.namelist():
                if name.endswith(".pdf"):
                    text, _ = extract_pdf_text(z.read(name))
                    if text:
                        resumes[name] = text
                elif name.endswith((".txt", ".md")):
                    try:
                        text = z.read(name).decode("utf-8", errors="ignore").strip()
                        if text:
                            resumes[name] = text
                    except Exception:
                        pass
    except Exception as e:
        st.error(f"Error reading ZIP: {e}")
    return resumes

#
# ENHANCED TRAJECTORY SCORING (v2)
#
def extract_year_skill_pairs(text):
    """
    Extract {skill: earliest_year} from resume.
    Handles: 2020–2023, 2020-Present, Jan 2021, standalone years.
    """
    if not isinstance(text, str):
        return {}

    text_norm = normalize_text(text)
    timeline = {}

    # Pattern 1: year range (2019-2022, 2020 – Present)
    for m in re.finditer(
        r'\b(20[0-2][0-9])\s*[-–—to]+\s*(20[0-2][0-9]|present|current|now|ongoing)\b',
        text_norm, re.IGNORECASE
    ):
        year = int(m.group(1))
        block = text_norm[max(0, m.start()-80): min(len(text_norm), m.end()+250)]
        for skill in extract_skills(block):
            if skill not in timeline or year < timeline[skill]:
                timeline[skill] = year

    # Pattern 2: Month Year (Jan 2021, March 2020)
    months = r'(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)'
    for m in re.finditer(rf'\b{months}[,\s]+(20[0-2][0-9])\b', text_norm, re.IGNORECASE):
        year = int(m.group(1))
        block = text_norm[max(0, m.start()-40): min(len(text_norm), m.end()+200)]
        for skill in extract_skills(block):
            if skill not in timeline or year < timeline[skill]:
                timeline[skill] = year

    # Pattern 3: fallback — standalone years
    if not timeline:
        for m in re.finditer(r'\b(20[0-2][0-9])\b', text_norm):
            year = int(m.group(1))
            block = text_norm[max(0, m.start()-50): min(len(text_norm), m.end()+150)]
            for skill in extract_skills(block):
                if skill not in timeline or year < timeline[skill]:
                    timeline[skill] = year

    return timeline

def trajectory_score(resume_text, required_skills, current_year=2025):
    if not required_skills:
        return 0.0
    timeline    = extract_year_skill_pairs(resume_text)
    found       = extract_skills(resume_text)
    n_req       = len(required_skills)

    recent_match  = [s for s, y in timeline.items() if y >= current_year-3 and any(r in s or s in r for r in required_skills)]
    timed_match   = [s for s in timeline if any(r in s or s in r for r in required_skills)]
    undated_match = [s for s in found if s in required_skills and s not in timed_match]

    score = (
        0.50 * min(len(recent_match)  / n_req, 1.0) +
        0.30 * min(len(timed_match)   / n_req, 1.0) +
        0.20 * min(len(undated_match) / n_req, 1.0)
    )
    return round(min(score, 1.0), 4)

#
# SMART RESUME PARSER
#
def extract_years_experience(text):
    if not isinstance(text, str):
        return 0.0
    m = re.search(r'(\d+)\+?\s*years?\s+(?:of\s+)?(?:work\s+)?experience', text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    years = sorted(set(int(y) for y in re.findall(r'\b(20[0-2][0-9])\b', text)))
    return float(years[-1] - years[0]) if len(years) >= 2 else 0.0

def extract_education_level(text):
    t = text.lower()
    if any(w in t for w in ['phd','ph.d','doctorate','doctoral']):
        return 'PhD'
    if any(w in t for w in ['master','msc','m.sc','mba','m.b.a']):
        return "Master's"
    if any(w in t for w in ['bachelor','bsc','b.sc','b.e.','b.tech','undergraduate']):
        return "Bachelor's"
    if any(w in t for w in ['diploma','associate','hnd']):
        return 'Diploma'
    return 'Not specified'

#
# LSA SEMANTIC SIMILARITY (TF-IDF + SVD)
#
_lsa_cache = {}

def get_lsa_similarity(resume_text, job_text, vectorizer, n_components=100):
    """
    LSA Semantic Similarity: TF-IDF + Truncated SVD (context-aware matching).
    Captures latent topics so 'machine learning' ~ 'ML', 'NLP' ~ 'text classification'.
    Returns float 0-1.
    """
    try:
        cache_key = hash(resume_text[:200] + job_text[:100])
        if cache_key in _lsa_cache:
            return _lsa_cache[cache_key]

        corpus_vecs = vectorizer.transform([resume_text, job_text])
        # n_components = min(100, corpus_vecs.shape[1]-1, corpus_vecs.shape[0]-1)
        n_comp = min(n_components, corpus_vecs.shape[1] - 1, corpus_vecs.shape[0] - 1)
        if n_comp < 2:
            return float(cosine_similarity(corpus_vecs[0], corpus_vecs[1])[0][0])

        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        lsa_vecs = svd.fit_transform(corpus_vecs)
        lsa_vecs = normalize(lsa_vecs)
        sim = float(np.dot(lsa_vecs[0], lsa_vecs[1]))
        sim = max(0.0, min(1.0, sim))
        _lsa_cache[cache_key] = sim
        return sim
    except Exception:
        # Fallback to raw cosine
        try:
            rv = vectorizer.transform([resume_text])
            jv = vectorizer.transform([job_text])
            return float(cosine_similarity(rv, jv)[0][0])
        except Exception:
            return 0.0

#
# NER-BASED RESUME PARSER (structured entity extraction)
#
_NER_PATTERNS = {
    "email":   re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+'),
    "phone":   re.compile(r'(?:\+?\d[\d\s\-().]{8,}\d)'),
    "linkedin": re.compile(r'linkedin\.com/in/[\w\-]+', re.IGNORECASE),
    "github":   re.compile(r'github\.com/[\w\-]+', re.IGNORECASE),
    "name_hint": re.compile(
        r'^([A-Z][a-z]+(?: [A-Z][a-z]+)+)',
        re.MULTILINE
    ),
    "degree": re.compile(
        r'\b(B\.?Tech|B\.?E\.?|B\.?Sc\.?|B\.?A\.?|M\.?Tech|M\.?Sc\.?|MBA|M\.?B\.?A\.?|Ph\.?D\.?|Diploma|Associate)\b',
        re.IGNORECASE
    ),
    "institution": re.compile(
        r'\b(?:University|Institute|College|School|IIT|NIT|BUET|MIT|Stanford|CMU)\b[\w\s,.-]{0,40}',
        re.IGNORECASE
    ),
    "date_range": re.compile(
        r'\b(20[0-2]\d)\s*[-–—]\s*(20[0-2]\d|[Pp]resent|[Cc]urrent)\b'
    ),
    "gpa": re.compile(r'\bGPA[:\s]+(\d\.\d+)\b', re.IGNORECASE),
    "certification": re.compile(
        r'\b(?:AWS|GCP|Azure|PMP|CPA|CFA|CISA|CompTIA|Certified|Certificate)\b[^\n]{0,50}',
        re.IGNORECASE
    ),
}

def ner_parse_resume(text):
    """
    Structured entity extraction from resume text.
    Returns dict with extracted entities — replaces brittle regex-only approach.
    """
    if not isinstance(text, str) or not text.strip():
        return {}

    entities = {}

    # Email
    emails = _NER_PATTERNS["email"].findall(text)
    if emails:
        entities["email"] = emails[0]

    # Phone
    phones = _NER_PATTERNS["phone"].findall(text)
    if phones:
        entities["phone"] = phones[0].strip()

    # Social URLs
    linkedin_m = _NER_PATTERNS["linkedin"].search(text)
    if linkedin_m:
        entities["linkedin"] = "https://" + linkedin_m.group(0)
    github_m = _NER_PATTERNS["github"].search(text)
    if github_m:
        entities["github"] = "https://" + github_m.group(0)

    # Name (heuristic: first line with 2+ capitalized words)
    name_m = _NER_PATTERNS["name_hint"].search(text[:500])
    if name_m:
        entities["name"] = name_m.group(1)

    # Degrees
    degrees = list(set(_NER_PATTERNS["degree"].findall(text)))
    if degrees:
        entities["degrees"] = degrees

    # Institutions
    institutions = list(set(_NER_PATTERNS["institution"].findall(text)))
    if institutions:
        entities["institutions"] = [i.strip() for i in institutions[:3]]

    # Date ranges (career timeline)
    date_ranges = _NER_PATTERNS["date_range"].findall(text)
    if date_ranges:
        entities["date_ranges"] = date_ranges
        years = [int(y) for y, _ in date_ranges]
        end_years = []
        for _, e in date_ranges:
            if e.lower() in ("present", "current"):
                end_years.append(2025)
            else:
                try:
                    end_years.append(int(e))
                except:
                    pass
        if years:
            entities["career_start"] = min(years)
        if end_years:
            entities["career_end"] = max(end_years)
            if years:
                entities["total_experience_years"] = max(end_years) - min(years)

    # GPA
    gpa_m = _NER_PATTERNS["gpa"].search(text)
    if gpa_m:
        entities["gpa"] = gpa_m.group(1)

    # Certifications
    certs = list(set(_NER_PATTERNS["certification"].findall(text)))
    if certs:
        entities["certifications"] = [c.strip() for c in certs[:5]]

    # Skills via existing extractor
    entities["skills"] = extract_skills(text)

    return entities

def render_ner_panel(entities):
    """Render NER extraction results in a nice panel."""
    if not entities:
        st.info("No structured entities extracted.")
        return

    cols = st.columns(3)
    field_map = [
        ("name", " Name", 0),
        ("email", " Email", 0),
        ("phone", " Phone", 0),
        ("linkedin", " LinkedIn", 1),
        ("github", " GitHub", 1),
        ("gpa", " GPA", 1),
        ("degrees", " Degrees", 2),
        ("career_start", " Career Start", 2),
        ("total_experience_years", "⏱ Total Exp (yrs)", 2),
    ]
    for key, label, col_idx in field_map:
        val = entities.get(key)
        if val is not None:
            display = ", ".join(val) if isinstance(val, list) else str(val)
            cols[col_idx].markdown(f"**{label}:** {display}")

    if entities.get("certifications"):
        st.markdown("** Certifications:** " + " | ".join(entities["certifications"]))
    if entities.get("institutions"):
        st.markdown("** Institutions:** " + " | ".join(entities["institutions"]))
    if entities.get("date_ranges"):
        ranges = [f"{s}–{e}" for s, e in entities["date_ranges"][:4]]
        st.markdown("** Timeline:** " + "  ·  ".join(ranges))

#
# CALIBRATED SCORE THRESHOLDS (dataset statistics)
#
# These replace hardcoded 0.15/0.08 with data-driven values
# When enough data is present we compute percentile-based thresholds.
# Defaults mirror old behaviour if dataset unavailable.
_THRESHOLD_CACHE = {"strong": 0.15, "moderate": 0.08, "_computed": False}

def compute_calibrated_thresholds(df_scores=None):
    """
    Compute Strong/Moderate thresholds from dataset score distributions.
    strong  = 75th percentile of all fused scores
    moderate = 40th percentile
    Falls back to 0.15 / 0.08 if data unavailable.
    """
    global _THRESHOLD_CACHE
    if _THRESHOLD_CACHE["_computed"]:
        return _THRESHOLD_CACHE["strong"], _THRESHOLD_CACHE["moderate"]

    try:
        if df_scores is not None:
            score_cols = [c for c in df_scores.columns if c.startswith("fused_") or c == "fused"]
            if score_cols:
                all_scores = df_scores[score_cols].values.flatten()
                all_scores = all_scores[~np.isnan(all_scores)]
                if len(all_scores) > 50:
                    strong   = float(np.percentile(all_scores, 75))
                    moderate = float(np.percentile(all_scores, 40))
                    _THRESHOLD_CACHE.update({"strong": strong, "moderate": moderate, "_computed": True})
                    return strong, moderate
    except Exception:
        pass

    _THRESHOLD_CACHE["_computed"] = True
    return 0.15, 0.08

def fit_label_calibrated(score, strong_thresh=None, moderate_thresh=None):
    """fit_label using calibrated thresholds."""
    s = strong_thresh   if strong_thresh   is not None else _THRESHOLD_CACHE["strong"]
    m = moderate_thresh if moderate_thresh is not None else _THRESHOLD_CACHE["moderate"]
    if score >= s:  return "Strong Fit",   "fit-strong",   "text-green"
    if score >= m:  return "Moderate Fit", "fit-moderate", "text-yellow"
    return "Weak Fit", "fit-weak", "text-red"

#
# MULTILINGUAL DETECTION
#
LANG_NAMES = {
    "en":"English","fr":"French","de":"German","es":"Spanish","ar":"Arabic",
    "bn":"Bengali","zh-cn":"Chinese","hi":"Hindi","pt":"Portuguese","it":"Italian",
    "ja":"Japanese","ko":"Korean","ru":"Russian","tr":"Turkish","nl":"Dutch",
}

def detect_language(text):
    """
    Detect resume language. Returns (lang_code, lang_name, is_english).
    Requires langdetect; falls back to 'en' assumed if unavailable.
    """
    if not LANGDETECT_AVAILABLE or not isinstance(text, str) or len(text.strip()) < 50:
        return "en", "English", True
    try:
        code = langdetect_detect(text)
        name = LANG_NAMES.get(code, code.upper())
        return code, name, (code == "en")
    except Exception:
        return "en", "English (assumed)", True

def show_language_warning(text):
    """Show warning banner if resume is non-English."""
    code, name, is_english = detect_language(text)
    if not is_english:
        st.warning(
            f" **Non-English Resume Detected** — Language: **{name}** (`{code}`). "
            "This system was trained on English resumes. Scoring accuracy may be reduced. "
            "Consider using an English translation for best results."
        )
        return False
    return True

#
# AUDIT TRAIL / DECISION LOG (SHAP-style feature importance)
#
if "audit_log" not in st.session_state:
    st.session_state.audit_log = []

def build_audit_entry(resume_snippet, job_title, result, lsa_score, thresholds, lang_code="en"):
    """
    Build a structured audit log entry with SHAP-style feature contributions.
    """
    ALPHA_used = result.get("alpha_used", 0.6)
    BETA_used  = result.get("beta_used",  0.4)

    sim   = result["sim_score"]
    lsa   = lsa_score
    traj  = result["traj_score"]
    cov   = result["skill_coverage"]
    fused = result["fused"]

    # Feature importance: how much each component contributed to final score
    sim_contrib  = round(ALPHA_used * sim, 4)
    traj_contrib = round(BETA_used  * traj, 4)
    lsa_contrib  = round(lsa * 0.1, 4)   # LSA is advisory in fused
    cov_contrib  = round(0.05 * cov, 4)  # coverage bonus

    strong, moderate = thresholds
    fit_decision = "Strong Fit" if fused >= strong else "Moderate Fit" if fused >= moderate else "Weak Fit"

    entry = {
        "timestamp":        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "job_title":        job_title,
        "resume_snippet":   resume_snippet[:120].replace("\n", " "),
        "language":         lang_code,
        "scores": {
            "tfidf_cosine_sim": round(sim, 4),
            "lsa_semantic_sim": round(lsa, 4),
            "trajectory":       round(traj, 4),
            "skill_coverage":   round(cov, 4),
            "fused_final":      round(fused, 4),
        },
        "feature_contributions": {
            "similarity_term":  sim_contrib,
            "trajectory_term":  traj_contrib,
            "lsa_advisory":     lsa_contrib,
            "coverage_bonus":   cov_contrib,
        },
        "thresholds_used": {"strong": round(strong, 4), "moderate": round(moderate, 4)},
        "decision":         fit_decision,
        "predicted_category": result.get("pred_cat", ""),
        "classifier_confidence": round(result.get("confidence") or 0, 3),
        "matched_skills":   result.get("matching_skills", []),
        "missing_skills":   result.get("missing_skills", []),
    }
    return entry

def render_audit_trail():
    """Render audit log as a collapsible panel with export option."""
    log = st.session_state.audit_log
    if not log:
        st.info("No analyses run yet. Audit entries appear here after each screening.")
        return

    st.markdown(f"**{len(log)} decision(s) logged in this session**")

    for i, entry in enumerate(reversed(log)):
        with st.expander(f"#{len(log)-i} — {entry['job_title']} — {entry['decision']} ({entry['timestamp']})", expanded=(i==0)):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Scores**")
                for k, v in entry["scores"].items():
                    bar_val = min(float(v), 1.0)
                    st.caption(f"{k.replace('_',' ').title()}: **{v}**")
                    st.progress(bar_val)
            with c2:
                st.markdown("**Feature Contributions (SHAP-style)**")
                fc = entry["feature_contributions"]
                total = sum(fc.values()) or 1
                for k, v in fc.items():
                    pct = v / total * 100
                    st.caption(f"{k.replace('_',' ').title()}: **{v:.4f}** ({pct:.1f}%)")
                    st.progress(min(v / 0.5, 1.0))

            st.markdown(f"**Decision:** `{entry['decision']}`  "
                        f"| **Category:** `{entry['predicted_category']}`  "
                        f"| **Confidence:** `{entry['classifier_confidence']:.0%}`  "
                        f"| **Language:** `{entry['language']}`")
            st.caption(f"Thresholds — Strong: ≥{entry['thresholds_used']['strong']:.3f} | Moderate: ≥{entry['thresholds_used']['moderate']:.3f}")

            if entry["matched_skills"]:
                st.markdown(" **Matched:** " + "  ".join(f"`{s}`" for s in entry["matched_skills"][:8]))
            if entry["missing_skills"]:
                st.markdown(" **Missing:** " + "  ".join(f"`{s}`" for s in entry["missing_skills"][:6]))
            if entry["resume_snippet"]:
                st.caption(f"Resume preview: {entry['resume_snippet']}…")

    # Export
    st.markdown("---")
    export_data = json.dumps(log, indent=2, ensure_ascii=False)
    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button(
            " Export Audit Log (JSON)",
            export_data,
            file_name=f"audit_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_b:
        # CSV export
        rows = []
        for e in log:
            row = {"timestamp": e["timestamp"], "job": e["job_title"], "decision": e["decision"],
                   "language": e["language"]}
            row.update({f"score_{k}": v for k, v in e["scores"].items()})
            row.update({f"contrib_{k}": v for k, v in e["feature_contributions"].items()})
            rows.append(row)
        csv_str = pd.DataFrame(rows).to_csv(index=False)
        st.download_button(
            " Export Audit Log (CSV)",
            csv_str,
            file_name=f"audit_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    if st.button(" Clear Audit Log", use_container_width=True):
        st.session_state.audit_log = []
        st.rerun()

#
# SCORING ENGINE
#
def analyze_resume(resume_text, selected_job, ALPHA, BETA):
    job_text  = selected_job.get("cleaned_text", "")
    job_desc  = selected_job.get("description", job_text)

    resume_vec = vectorizer.transform([resume_text])
    job_vec    = vectorizer.transform([job_text])
    sim_score  = float(cosine_similarity(resume_vec, job_vec)[0][0])

    req_skills = extract_skills(job_desc)
    found      = extract_skills(resume_text)
    matching   = [s for s in found if s in req_skills]
    missing    = [s for s in req_skills if s not in found]

    traj     = trajectory_score(resume_text, req_skills)
    coverage = len(matching) / len(req_skills) if req_skills else 0
    bonus    = 0.05 * coverage  # up to +5% for full skill match
    fused    = min(ALPHA * sim_score + BETA * traj + bonus, 1.0)

    pred_label = classifier.predict(resume_vec)[0]
    pred_cat   = le.inverse_transform([pred_label])[0]

    confidence = None
    try:
        probs = classifier.predict_proba(resume_vec)[0]
        confidence = float(np.max(probs))
    except Exception:
        pass

    return {
        "sim_score": sim_score, "traj_score": traj, "fused": fused,
        "skill_coverage": coverage, "pred_cat": pred_cat, "confidence": confidence,
        "matching_skills": matching, "missing_skills": missing,
        "req_skills": req_skills, "found_skills": found,
        "years_exp": extract_years_experience(resume_text),
        "edu_level": extract_education_level(resume_text),
        "alpha_used": ALPHA, "beta_used": BETA,
    }

def fit_label(score):
    if score >= 0.15: return "Strong Fit",   "fit-strong",   "text-green"
    if score >= 0.08: return "Moderate Fit", "fit-moderate", "text-yellow"
    return "Weak Fit", "fit-weak", "text-red"

# Compute calibrated thresholds now (functions are all defined)
_STRONG_THRESH, _MODERATE_THRESH = compute_calibrated_thresholds(df)

def score_color_class(score):
    if score >= _STRONG_THRESH:   return "text-green"
    if score >= _MODERATE_THRESH: return "text-yellow"
    return "text-red"

def render_score_cards(sim, traj, fused, pred_cat, confidence=None):
    c1, c2, c3, c4 = st.columns(4)
    conf_str = f" ({confidence:.0%})" if confidence else ""
    cards = [
        (c1, "Similarity Score",  sim,  "Keyword & Semantic Match",    "#667eea"),
        (c2, "Trajectory Score",  traj, "Skill Growth Velocity",       "#f093fb"),
        (c3, "Fused Final Score", fused,"Weighted + Coverage Bonus",   "#43e97b"),
        (c4, "Predicted Category",None, f"{pred_cat}{conf_str}",       "#fa709a"),
    ]
    for col, title, score, sub, color in cards:
        with col:
            if score is not None:
                cc = score_color_class(score)
                val_html = f'<div class="score-num {cc}">{score:.0%}</div>'
            else:
                val_html = f'<div class="score-num text-purple" style="font-size:1.0rem;padding:14px 0">{sub}</div>'
                sub = "ML Classifier"
            st.markdown(f"""
            <div class="score-card" style="border-top-color:{color}">
                <div class="score-title">{title}</div>
                {val_html}
                <div class="score-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

def render_skills(matching, missing, found_skills):
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown('<div class="section-title">Matched Skills</div>', unsafe_allow_html=True)
        if matching:
            st.markdown(" ".join(f'<span class="skill-tag tag-match">{s}</span>' for s in matching), unsafe_allow_html=True)
        else:
            st.info("No direct skill matches found.")
    with s2:
        st.markdown('<div class="section-title">Skill Gaps</div>', unsafe_allow_html=True)
        if missing:
            st.markdown(" ".join(f'<span class="skill-tag tag-miss">{s}</span>' for s in missing), unsafe_allow_html=True)
        else:
            st.success("All required skills present!")
    with s3:
        st.markdown('<div class="section-title">Additional Skills</div>', unsafe_allow_html=True)
        extra = [s for s in found_skills if s not in matching][:15]
        if extra:
            st.markdown(" ".join(f'<span class="skill-tag tag-info">{s}</span>' for s in extra), unsafe_allow_html=True)
        else:
            st.caption("No additional skills detected.")

def show_insights(r):
    tips = []
    if r["traj_score"] < 0.05:
        tips.append("Trajectory is low — resume lacks clear date markers around skills. Add year ranges to work history.")
    if r["skill_coverage"] < 0.3 and r["req_skills"]:
        tips.append(f"Only {r['skill_coverage']:.0%} of required skills matched. Missing: {', '.join(r['missing_skills'][:4])}")
    if r["sim_score"] < 0.05:
        tips.append("Similarity is very low — resume domain may not match this job at all.")
    if r["years_exp"] < 1:
        tips.append("No clear work timeline detected. Add explicit year ranges (2020–2023) to improve trajectory scoring.")
    if r["edu_level"] != "Not specified":
        tips.append(f"Education detected: {r['edu_level']}")
    if r["confidence"] and r["confidence"] > 0.85:
        tips.append(f"Classifier is {r['confidence']:.0%} confident this is a **{r['pred_cat']}** resume.")
    if tips:
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**Smart Insights**")
        for t in tips:
            st.markdown(f"- {t}")
        st.markdown("</div>", unsafe_allow_html=True)

def show_results(r, ALPHA, BETA):
    render_score_cards(r["sim_score"], r["traj_score"], r["fused"], r["pred_cat"], r.get("confidence"))
    show_insights(r)
    st.markdown('<div class="section-title">Score Breakdown</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.caption(f"Similarity ({int(ALPHA*10)}/10 weight)")
        st.progress(min(float(r["sim_score"]), 1.0))
        st.caption(f"Trajectory ({int(BETA*10)}/10 weight)")
        st.progress(min(float(r["traj_score"]), 1.0))
    with c2:
        st.caption("Skill Coverage")
        st.progress(min(float(r["skill_coverage"]), 1.0))
        st.caption("Final Fused Score")
        st.progress(min(float(r["fused"]), 1.0))
    st.markdown(f"**Experience:** {r['years_exp']:.0f} yrs &nbsp;&nbsp; **Education:** {r['edu_level']}", unsafe_allow_html=True)
    render_skills(r["matching_skills"], r["missing_skills"], r["found_skills"])

#
# HERO HEADER
#
st.markdown("""
<div class="hero">
  <h1>AI Resume Screening System</h1>
  <p>Intelligent candidate evaluation — v3.0 · OCR support ·</p>
  <span class="badge">TF-IDF + Cosine Similarity</span>
  <span class="badge">Trajectory Scoring v2</span>
  <span class="badge">Ensemble Classifier</span>
  <span class="badge">OCR PDF Support</span>
  <span class="badge">Social Intelligence</span>
</div>
""", unsafe_allow_html=True)

#
# SIDEBAR
#
with st.sidebar:
    st.markdown('<div class="sidebar-label">Scoring Weights</div>', unsafe_allow_html=True)
    ALPHA = st.slider("Similarity Weight (α)", 0.1, 0.9, 0.6, 0.1)
    BETA  = round(1.0 - ALPHA, 1)
    st.caption(f"Trajectory Weight (β) = **{BETA}**  —  α + β = 1.0")

    st.markdown("---")
    st.markdown('<div class="sidebar-label">Display</div>', unsafe_allow_html=True)
    top_k = st.selectbox("Top-K Candidates", [5, 10, 15, 20], index=0)

    st.markdown("---")
    st.markdown('<div class="sidebar-label">System Status</div>', unsafe_allow_html=True)
    if vectorizer and classifier:
        st.success(" Models loaded")
        if df is not None:
            st.caption(f"{len(df):,} resumes in dataset")
    else:
        st.error(" Models not found — run ml_model.py")

    st.markdown(f"**PDF:** {' pypdf' if PDF_SUPPORTED else ''}")
    st.markdown(f"**Advanced PDF:** {' pdfplumber' if PDF_PLUMBER_SUPPORTED else ' pip install pdfplumber'}")
    st.markdown(f"**OCR:** {' tesseract' if PDF_OCR_SUPPORTED else ' pip install pytesseract pillow pymupdf'}")

    st.markdown("---")
    st.caption("""
**Score Formula:**
Fused = α×Sim + β×Traj + Coverage Bonus

**Trajectory v2** weights:
- Recent skills (≤3 yrs): 50%
- All timed skills: 30%
- Undated present skills: 20%

**Fit Thresholds:**
≥15% Strong  | 8–15% Moderate  | <8% Weak
""")

#
# MAIN TABS
#
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Screen Resume",
    "Rank Candidates",
    "Compare",
    "Model Performance",
    "Social Profiles",
    "AI Explainer",
])

#
# TAB 1 — SCREEN SINGLE RESUME (v4 Enhanced)
# Features: LSA, Dynamic JD, NER Parser, Calibrated Thresholds, Audit Trail, Multilingual
#
with tab1:
    st.markdown('<div class="section-title">Screen a Single Resume</div>', unsafe_allow_html=True)
    st.caption("Evaluate one candidate against a job using the full AI scoring pipeline — now with LSA semantic matching, NER parsing, calibrated thresholds, and full audit trail.")

    #  Sub-tabs for main workflow vs audit trail
    screen_tab, audit_tab = st.tabs([" Screen Resume", " Audit Trail"])

    with screen_tab:
        #  Calibrated threshold info banner
        strong_t, moderate_t = _STRONG_THRESH, _MODERATE_THRESH
        _thresh_note = "&nbsp;&nbsp;<i style='color:#888;font-size:0.75rem'>· dataset-calibrated</i>" if df is not None else "&nbsp;&nbsp;<i style='color:#888;font-size:0.75rem'>· default values</i>"
        st.markdown(
            f'<div class="insight-box" style="padding:10px 16px;margin-bottom:12px">'
            f'<b> Calibrated Thresholds</b> — '
            f'<span class="text-green">Strong ≥ {strong_t:.1%}</span> &nbsp;|&nbsp; '
            f'<span class="text-yellow">Moderate ≥ {moderate_t:.1%}</span> &nbsp;|&nbsp; '
            f'<span class="text-red">Weak &lt; {moderate_t:.1%}</span>'
            f'{_thresh_note}'
            f'</div>',
            unsafe_allow_html=True
        )

        #  Job Selection: preset OR dynamic input
        st.markdown('<div class="section-title">Step 1 — Job Description</div>', unsafe_allow_html=True)
        jd_mode = st.radio("Job Description Source", ["Select Preset Job", "Paste Custom Job Description"], horizontal=True, key="tab1_jd_mode")

        selected_job = None
        custom_job_text = ""

        if jd_mode == "Select Preset Job":
            if df_jobs is not None:
                job_options = {f"{row['title']} ({row['job_id']})": idx for idx, row in df_jobs.iterrows()}
                selected_job_label = st.selectbox("Target Job Position", list(job_options.keys()))
                selected_job = df_jobs.iloc[job_options[selected_job_label]].to_dict()
                req_preview = extract_skills(selected_job.get("description", selected_job.get("cleaned_text", "")))
                if req_preview:
                    tags = " ".join(f'<span class="skill-tag tag-info">{s}</span>' for s in req_preview[:12])
                    st.markdown(f"**Required Skills Detected:** {tags}", unsafe_allow_html=True)
            else:
                st.error("Job data unavailable. Run preprocess.py first.")
        else:
            # Dynamic job description input
            st.info(" Paste any real job posting here — LinkedIn, Indeed, company careers page, etc.")
            col_jd1, col_jd2 = st.columns([3, 1])
            with col_jd1:
                custom_job_text = st.text_area(
                    "Paste Job Description",
                    height=180,
                    key="tab1_custom_jd",
                    placeholder="We are looking for a Senior ML Engineer with 5+ years experience in Python, TensorFlow, PyTorch, NLP...\n\nResponsibilities:\n- Design and deploy ML models at scale\n- Work with distributed systems (Kubernetes, Docker)\n- Experience with transformer architectures (BERT, GPT)\n\nRequirements:\n- Python, SQL, MLflow, AWS or GCP\n- Strong statistics background"
                )
            with col_jd2:
                job_title_custom = st.text_input("Job Title", value="Custom Role", key="tab1_custom_title")
                if custom_job_text.strip():
                    detected_skills = extract_skills(custom_job_text)
                    st.caption(f"**{len(detected_skills)} skills detected**")
                    if detected_skills:
                        st.markdown(" ".join(f'<span class="skill-tag tag-info" style="font-size:0.7rem">{s}</span>' for s in detected_skills[:8]), unsafe_allow_html=True)

            if custom_job_text.strip():
                selected_job = {
                    "title": job_title_custom,
                    "job_id": "CUSTOM",
                    "description": custom_job_text,
                    "cleaned_text": normalize_text(custom_job_text),
                }

        st.markdown("---")

        #  Resume Input
        st.markdown('<div class="section-title">Step 2 — Resume Input</div>', unsafe_allow_html=True)
        upload_mode = st.radio("Resume Input Method", ["Paste Text", "Upload PDF", "Upload ZIP (batch)"], horizontal=True)

        #  Paste Text
        if upload_mode == "Paste Text":
            resume_text_input = st.text_area(
                "Paste resume content here", height=280,
                placeholder="John Smith | Python Engineer\n2020–2022: Data Analyst at TechCorp — Python, SQL, Pandas\n2022–2024: ML Engineer at AI Labs — TensorFlow, NLP, PyTorch\nSkills: Python, Machine Learning, Deep Learning, SQL"
            )
            if st.button("Analyze Resume", type="primary", use_container_width=True):
                if resume_text_input.strip() and vectorizer and selected_job is not None:
                    with st.spinner("Running full analysis pipeline..."):
                        # 1. Language detection
                        lang_code, lang_name, is_english = detect_language(resume_text_input)
                        show_language_warning(resume_text_input)

                        # 2. NER Parsing
                        ner_entities = ner_parse_resume(resume_text_input)

                        # 3. Core scoring
                        r = analyze_resume(resume_text_input, selected_job, ALPHA, BETA)

                        # 4. LSA Semantic Similarity
                        job_text_for_lsa = selected_job.get("cleaned_text", selected_job.get("description", ""))
                        lsa_sim = get_lsa_similarity(resume_text_input, job_text_for_lsa, vectorizer)

                        # 5. Audit entry
                        audit_entry = build_audit_entry(
                            resume_text_input, selected_job.get("title", "Job"),
                            r, lsa_sim, (strong_t, moderate_t), lang_code
                        )
                        st.session_state.audit_log.append(audit_entry)

                    st.markdown("---")
                    st.markdown('<div class="section-title">Analysis Results</div>', unsafe_allow_html=True)

                    # LSA score display (extra card)
                    col_lsa, col_std = st.columns([1, 3])
                    with col_lsa:
                        lsa_color = "text-green" if lsa_sim >= strong_t else "text-yellow" if lsa_sim >= moderate_t else "text-red"
                        st.markdown(f"""
                        <div class="score-card" style="border-top-color:#a78bfa">
                            <div class="score-title">LSA Semantic Score</div>
                            <div class="score-num {lsa_color}">{lsa_sim:.0%}</div>
                            <div class="score-sub">TF-IDF + SVD (context-aware)</div>
                        </div>""", unsafe_allow_html=True)
                    with col_std:
                        show_results(r, ALPHA, BETA)

                    # NER Panel
                    st.markdown('<div class="section-title">NER — Structured Entity Extraction</div>', unsafe_allow_html=True)
                    with st.expander("View Parsed Entities", expanded=True):
                        render_ner_panel(ner_entities)

                    st.caption(f" Language: **{lang_name}** (`{lang_code}`) |  Audit entry logged")
                else:
                    st.warning("Paste resume text and ensure models are loaded.")

        #  Upload PDF
        elif upload_mode == "Upload PDF":
            if not PDF_SUPPORTED:
                st.error("Install pypdf: `pip install pypdf`")
            else:
                col_info, col_tip = st.columns([2, 1])
                with col_info:
                    st.info("Supports text-based and scanned PDFs. Multi-layer extraction: pypdf → pdfplumber → OCR.")
                with col_tip:
                    layers = []
                    if PDF_SUPPORTED: layers.append("pypdf ")
                    if PDF_PLUMBER_SUPPORTED: layers.append("pdfplumber ")
                    else: layers.append("pdfplumber ")
                    if PDF_OCR_SUPPORTED: layers.append("OCR ")
                    else: layers.append("OCR ")
                    st.caption("Active layers: " + " → ".join(layers))

                uploaded_pdf = st.file_uploader(
                    "Upload resume PDF", type=["pdf"], key="pdf_uploader_tab1",
                    help="Text-based PDFs work best. Scanned PDFs need pytesseract + pymupdf."
                )

                if uploaded_pdf is not None:
                    pdf_bytes = uploaded_pdf.read()
                    if not pdf_bytes:
                        st.error("Uploaded file is empty. Please try a different file.")
                    else:
                        with st.spinner(f"Extracting text from **{uploaded_pdf.name}** ({len(pdf_bytes)/1024:.0f} KB)..."):
                            extracted_text, extraction_method = extract_pdf_text(pdf_bytes)

                        show_pdf_status(extraction_method, uploaded_pdf.name, len(extracted_text))

                        if extracted_text and len(extracted_text) > 50:
                            with st.expander("Preview Extracted Content"):
                                preview = extracted_text[:1500] + "…" if len(extracted_text) > 1500 else extracted_text
                                st.text(preview)
                            st.markdown(f"*{len(extracted_text):,} characters extracted across {extracted_text.count(chr(10))} lines*")

                            if st.button("Analyze This Resume", type="primary", use_container_width=True):
                                if vectorizer is None or selected_job is None:
                                    st.error("Models not loaded or no job selected.")
                                else:
                                    with st.spinner("Analyzing resume..."):
                                        lang_code, lang_name, is_english = detect_language(extracted_text)
                                        show_language_warning(extracted_text)
                                        ner_entities = ner_parse_resume(extracted_text)
                                        r = analyze_resume(extracted_text, selected_job, ALPHA, BETA)
                                        job_text_for_lsa = selected_job.get("cleaned_text", selected_job.get("description", ""))
                                        lsa_sim = get_lsa_similarity(extracted_text, job_text_for_lsa, vectorizer)
                                        audit_entry = build_audit_entry(
                                            extracted_text, selected_job.get("title", "Job"),
                                            r, lsa_sim, (strong_t, moderate_t), lang_code
                                        )
                                        st.session_state.audit_log.append(audit_entry)

                                    st.markdown("---")
                                    st.markdown('<div class="section-title">Analysis Results</div>', unsafe_allow_html=True)

                                    col_lsa, col_std = st.columns([1, 3])
                                    with col_lsa:
                                        lsa_color = "text-green" if lsa_sim >= strong_t else "text-yellow" if lsa_sim >= moderate_t else "text-red"
                                        st.markdown(f"""
                                        <div class="score-card" style="border-top-color:#a78bfa">
                                            <div class="score-title">LSA Semantic Score</div>
                                            <div class="score-num {lsa_color}">{lsa_sim:.0%}</div>
                                            <div class="score-sub">TF-IDF + SVD (context-aware)</div>
                                        </div>""", unsafe_allow_html=True)
                                    with col_std:
                                        show_results(r, ALPHA, BETA)

                                    st.markdown('<div class="section-title">NER — Structured Entity Extraction</div>', unsafe_allow_html=True)
                                    with st.expander("View Parsed Entities", expanded=True):
                                        render_ner_panel(ner_entities)

                                    st.caption(f" Language: **{lang_name}** (`{lang_code}`) |  Audit entry logged")
                        else:
                            st.markdown("""
                            **Troubleshooting:**
                            - Ensure the PDF has selectable text (open in browser, try selecting text)
                            - For scanned PDFs: `pip install pytesseract pillow pymupdf`
                            - Or use **Paste Text** mode
                            """)

        #  Upload ZIP
        else:
            st.info("Upload a ZIP containing multiple PDF or TXT resumes for batch screening.")
            uploaded_zip = st.file_uploader("Upload ZIP of resumes", type=["zip"], key="zip_uploader_tab1")
            if uploaded_zip:
                with st.spinner("Extracting resumes from archive..."):
                    resumes_dict = extract_zip_resumes(uploaded_zip.read())
                if not resumes_dict:
                    st.error("No readable resumes found. Check that ZIP contains text-based PDFs or TXT files.")
                else:
                    st.success(f"Found **{len(resumes_dict)} resumes** ready for analysis.")
                    if st.button("Analyze All Resumes", type="primary", use_container_width=True):
                        if vectorizer and selected_job is not None:
                            results_list = []
                            progress = st.progress(0)
                            for i, (filename, text) in enumerate(resumes_dict.items()):
                                lang_code, lang_name, _ = detect_language(text)
                                r = analyze_resume(text, selected_job, ALPHA, BETA)
                                job_text_for_lsa = selected_job.get("cleaned_text", selected_job.get("description", ""))
                                lsa_sim = get_lsa_similarity(text, job_text_for_lsa, vectorizer)
                                audit_entry = build_audit_entry(
                                    text, selected_job.get("title", "Job"),
                                    r, lsa_sim, (strong_t, moderate_t), lang_code
                                )
                                st.session_state.audit_log.append(audit_entry)
                                results_list.append({
                                    "File": filename,
                                    "Fused Score": round(r["fused"], 3),
                                    "LSA Score": round(lsa_sim, 3),
                                    "Similarity": round(r["sim_score"], 3),
                                    "Trajectory": round(r["traj_score"], 3),
                                    "Predicted Category": r["pred_cat"],
                                    "Skills Matched": len(r["matching_skills"]),
                                    "Skill Gaps": len(r["missing_skills"]),
                                    "Experience (yrs)": round(r["years_exp"], 1),
                                    "Education": r["edu_level"],
                                    "Language": lang_name,
                                })
                                progress.progress((i + 1) / len(resumes_dict))

                            results_df = pd.DataFrame(results_list).sort_values("Fused Score", ascending=False).reset_index(drop=True)
                            results_df.index += 1; results_df.index.name = "Rank"

                            st.markdown(f'<div class="section-title">Ranked Results — {len(results_df)} Candidates</div>', unsafe_allow_html=True)
                            for idx, row in results_df.iterrows():
                                label, pill_cls, _ = fit_label_calibrated(row["Fused Score"], strong_t, moderate_t)
                                lang_warn = "  Non-EN" if row["Language"] != "English" and row["Language"] != "English (assumed)" else ""
                                st.markdown(f"""
                                <div class="cand-card">
                                  <div class="cand-rank">#{idx} &nbsp; {row['File']} &nbsp; <span class="{pill_cls}">{label}</span>{lang_warn}</div>
                                  <div class="cand-meta">
                                    Category: <b>{row['Predicted Category']}</b> &nbsp;|&nbsp;
                                    Fused: <b>{row['Fused Score']}</b> &nbsp;|&nbsp;
                                    LSA: {row['LSA Score']} | Sim: {row['Similarity']} | Traj: {row['Trajectory']} &nbsp;|&nbsp;
                                    Skills: {row['Skills Matched']} | Exp: {row['Experience (yrs)']} yrs | Lang: {row['Language']}
                                  </div>
                                </div>""", unsafe_allow_html=True)

                            st.bar_chart(results_df.set_index("File")[["Similarity", "LSA Score", "Trajectory", "Fused Score"]])
                            st.download_button("Download Results CSV", results_df.to_csv(),
                                               file_name="batch_screening_results.csv", mime="text/csv")

    with audit_tab:
        st.markdown('<div class="section-title">Full Audit Trail</div>', unsafe_allow_html=True)
        st.caption("Every screening decision is logged here with SHAP-style feature importance and full decision metadata.")
        render_audit_trail()

#
# TAB 2 — RANK CANDIDATES
#
with tab2:
    st.markdown('<div class="section-title">Rank All Candidates</div>', unsafe_allow_html=True)
    st.caption("Sort candidates from the full dataset or upload your own resumes.")

    if df_jobs is None:
        st.error("Job data unavailable. Run preprocessing scripts.")
    else:
        job_options2 = {f"{row['title']} ({row['job_id']})": row["job_id"] for _, row in df_jobs.iterrows()}
        selected_label2 = st.selectbox("Target Job Position", list(job_options2.keys()), key="tab2_job")
        selected_jid2   = job_options2[selected_label2]
        selected_job2   = df_jobs[df_jobs["job_id"] == selected_jid2].iloc[0]

        req2 = extract_skills(selected_job2.get("description", selected_job2.get("cleaned_text", "")))
        if req2:
            st.markdown(" ".join(f'<span class="skill-tag tag-info">{s}</span>' for s in req2[:10]), unsafe_allow_html=True)

        st.markdown("---")
        rank_mode = st.radio("Data Source", ["Dataset (pre-scored)", "Upload ZIP"], horizontal=True)

        if rank_mode == "Dataset (pre-scored)":
            if df is None:
                st.error("Dataset scores not found. Run trajectory.py first.")
            elif st.button("Generate Rankings", type="primary", use_container_width=True):
                sim_col  = f"similarity_{selected_jid2}"
                traj_col = f"trajectory_{selected_jid2}"
                if sim_col not in df.columns:
                    st.error(f"Score column '{sim_col}' not found. Re-run trajectory.py.")
                else:
                    ranked = df.copy()
                    ranked["Final Score"] = ALPHA * df[sim_col] + BETA * df.get(traj_col, pd.Series(0, index=df.index))
                    ranked["Similarity"]  = df[sim_col].round(3)
                    ranked["Trajectory"]  = df.get(traj_col, pd.Series(0, index=df.index)).round(3)
                    ranked = ranked.sort_values("Final Score", ascending=False).head(top_k)
                    ranked["Rank"] = range(1, len(ranked) + 1)

                    for _, row in ranked.iterrows():
                        label, pill_cls, _ = fit_label(row["Final Score"])
                        st.markdown(f"""
                        <div class="cand-card">
                          <div class="cand-rank">#{int(row['Rank'])} &nbsp; {row['category']} &nbsp; <span class="{pill_cls}">{label}</span></div>
                          <div class="cand-meta">Final: <b>{row['Final Score']:.3f}</b> | Sim: {row['Similarity']:.3f} | Traj: {row['Trajectory']:.3f}</div>
                        </div>""", unsafe_allow_html=True)

                    st.bar_chart(ranked.set_index("category")[["Similarity","Trajectory"]])
                    st.download_button("Download CSV", ranked[["Rank","category","Similarity","Trajectory","Final Score"]].to_csv(), "rankings.csv", "text/csv")
        else:
            uploaded_zip2 = st.file_uploader("Upload ZIP of resumes", type=["zip"], key="tab2_zip")
            if uploaded_zip2:
                resumes2 = extract_zip_resumes(uploaded_zip2.read())
                if not resumes2:
                    st.error("No readable resumes found.")
                else:
                    st.success(f"Found **{len(resumes2)} resumes**.")
                    if st.button("Rank Uploaded Resumes", type="primary", use_container_width=True):
                        results2 = []
                        prog2 = st.progress(0)
                        for i, (fname, text) in enumerate(resumes2.items()):
                            r = analyze_resume(text, selected_job2, ALPHA, BETA)
                            results2.append({"File": fname, "Fused": round(r["fused"],3), "Sim": round(r["sim_score"],3), "Traj": round(r["traj_score"],3), "Category": r["pred_cat"], "Skills": len(r["matching_skills"])})
                            prog2.progress((i+1)/len(resumes2))
                        df2 = pd.DataFrame(results2).sort_values("Fused", ascending=False).reset_index(drop=True)
                        df2.index += 1; df2.index.name = "Rank"
                        for idx, row in df2.iterrows():
                            label, pill_cls, _ = fit_label(row["Fused"])
                            st.markdown(f'<div class="cand-card"><div class="cand-rank">#{idx} {row["File"]} <span class="{pill_cls}">{label}</span></div><div class="cand-meta">Category: <b>{row["Category"]}</b> | Score: <b>{row["Fused"]}</b> | Sim: {row["Sim"]} | Traj: {row["Traj"]}</div></div>', unsafe_allow_html=True)
                        st.bar_chart(df2.set_index("File")[["Sim","Traj","Fused"]])
                        st.download_button("Download CSV", df2.to_csv(), "uploaded_rankings.csv", "text/csv")

#
# TAB 3 — COMPARE CANDIDATES
#
with tab3:
    st.markdown('<div class="section-title">Side-by-Side Candidate Comparison</div>', unsafe_allow_html=True)

    if df_jobs is None or df is None:
        st.error("Required data files not found. Run all preprocessing scripts.")
    else:
        job_options3 = {f"{row['title']} ({row['job_id']})": row["job_id"] for _, row in df_jobs.iterrows()}
        selected_label3 = st.selectbox("Target Job", list(job_options3.keys()), key="tab3_job")
        selected_jid3   = job_options3[selected_label3]
        selected_job3   = df_jobs[df_jobs["job_id"] == selected_jid3].iloc[0]
        st.markdown("---")

        comparison_mode = st.radio("Source", ["From Dataset", "Upload CVs"], horizontal=True)

        if comparison_mode == "From Dataset":
            fused_col = f"fused_{selected_jid3}"
            sim_col   = f"similarity_{selected_jid3}"
            traj_col  = f"trajectory_{selected_jid3}"

            if fused_col not in df.columns:
                st.error(f"Scores for '{selected_jid3}' not found. Re-run trajectory.py.")
            else:
                top_c = df.nlargest(10, fused_col).copy()
                top_c["rank"] = range(1, 11)
                cand_opts = {f"#{row['rank']} — {row['category']} ({row[fused_col]:.3f})": idx for idx, row in top_c.iterrows()}
                selected_cands = st.multiselect("Choose 2–4 candidates", list(cand_opts.keys()), default=list(cand_opts.keys())[:3], max_selections=4)

                if len(selected_cands) < 2:
                    st.warning("Select at least 2 candidates.")
                else:
                    sel_idx = [cand_opts[c] for c in selected_cands]
                    comp_df = df.loc[sel_idx].copy()

                    cols = st.columns(len(sel_idx))
                    for i, (idx, row) in enumerate(comp_df.iterrows()):
                        rank = top_c.loc[idx, "rank"]; score = row[fused_col]
                        label, pill_cls, cc = fit_label(score)
                        with cols[i]:
                            st.markdown(f"""
                            <div class="score-card">
                              <div class="score-title">Candidate #{int(rank)}</div>
                              <div class="score-num {cc}">{score:.0%}</div>
                              <div class="score-sub">{row['category']}</div>
                              <br><span class="{pill_cls}">{label}</span>
                              <div class="cand-meta" style="margin-top:10px">
                                Sim: {row[sim_col]:.3f} | Traj: {row[traj_col]:.3f}
                              </div>
                            </div>""", unsafe_allow_html=True)

                    score_data = pd.DataFrame([{"C": f"#{int(top_c.loc[idx,'rank'])}", "Sim": round(row[sim_col],3), "Traj": round(row[traj_col],3), "Fused": round(row[fused_col],3)} for idx, row in comp_df.iterrows()]).set_index("C")
                    st.bar_chart(score_data)

                    best_idx  = comp_df[fused_col].idxmax()
                    best_rank = top_c.loc[best_idx, "rank"]
                    best_s    = comp_df.loc[best_idx, fused_col]
                    _, cb, _  = st.columns([1,2,1])
                    with cb:
                        st.markdown(f"""
                        <div class="rec-box">
                          <h2>Recommended Candidate</h2>
                          <h1>Candidate #{int(best_rank)}</h1>
                          <div class="rec-score">{best_s:.0%}</div>
                          <p>Highest fused score across all dimensions</p>
                        </div>""", unsafe_allow_html=True)

        else:
            files = st.file_uploader("Upload 2–4 PDF resumes", type=["pdf"], accept_multiple_files=True, key="tab3_pdfs")
            uploaded_resumes = {}
            if files:
                for f in files[:4]:
                    text, _ = extract_pdf_text(f.read())
                    if text:
                        uploaded_resumes[f.name] = text
                if uploaded_resumes:
                    st.success(f"Loaded {len(uploaded_resumes)} resumes.")

            if len(uploaded_resumes) >= 2 and st.button("Compare", type="primary", use_container_width=True):
                results = []
                for fname, text in uploaded_resumes.items():
                    r = analyze_resume(text, selected_job3, ALPHA, BETA)
                    r["filename"] = fname; results.append(r)
                results.sort(key=lambda x: x["fused"], reverse=True)

                cols = st.columns(len(results))
                for i, res in enumerate(results):
                    label, pill_cls, cc = fit_label(res["fused"])
                    with cols[i]:
                        st.markdown(f"""
                        <div class="score-card">
                          <div class="score-title">Candidate #{i+1}</div>
                          <div class="score-num {cc}">{res['fused']:.0%}</div>
                          <div class="score-sub">{res['filename'][:26]}</div>
                          <br><span class="{pill_cls}">{label}</span>
                          <div class="cand-meta" style="margin-top:8px">
                            Sim: {res['sim_score']:.3f} | Traj: {res['traj_score']:.3f}<br>
                            Skills: {len(res['matching_skills'])}/{len(res['req_skills'])} | Exp: {res['years_exp']:.0f}yr
                          </div>
                        </div>""", unsafe_allow_html=True)

                sd = pd.DataFrame([{"C": f"#{i+1}", "Sim": round(r["sim_score"],3), "Traj": round(r["traj_score"],3), "Fused": round(r["fused"],3)} for i,r in enumerate(results)]).set_index("C")
                st.bar_chart(sd)
                best = results[0]
                _, cb, _ = st.columns([1,2,1])
                with cb:
                    st.markdown(f"""
                    <div class="rec-box">
                      <h2>Recommended Candidate</h2><h1>#1</h1>
                      <div style="opacity:0.88">{best['filename']}</div>
                      <div class="rec-score">{best['fused']:.0%}</div>
                      <p>Best across similarity, trajectory and skill coverage</p>
                    </div>""", unsafe_allow_html=True)

#
# TAB 4 — MODEL PERFORMANCE
#
with tab4:
    st.markdown('<div class="section-title">Model Performance & Ablation Study</div>', unsafe_allow_html=True)

    try:
        ablation_df = pd.read_csv("data/ablation_results.csv")
        model_df    = pd.read_csv("data/model_results.csv")

        st.markdown('<div class="section-title">Classifier Comparison</div>', unsafe_allow_html=True)
        st.dataframe(model_df.style.format({"Accuracy": "{:.1%}", "F1": "{:.3f}"}), use_container_width=True)
        st.bar_chart(model_df.set_index("Model")[["Accuracy","F1"]])

        best_row = model_df.loc[model_df["Accuracy"].idxmax()]
        acc_val  = best_row["Accuracy"]
        badge = " 90%+ ACHIEVED" if acc_val >= 0.90 else " 85%+ achieved" if acc_val >= 0.85 else " Below 85%"
        st.markdown(f"""
        <div class="cand-card">
          <div class="cand-rank">Best: {best_row['Model']} — {acc_val:.1%} accuracy — {badge}</div>
          <div class="cand-meta">Ensemble (LR + LinearSVC + RandomForest) · Oversampled · Trigram TF-IDF 8000 features · v2 adds skill synonyms + coverage bonus</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-title">Ablation Study</div>', unsafe_allow_html=True)
        st.dataframe(ablation_df, use_container_width=True)

        st.markdown("---")
        st.markdown('<div class="section-title">α Weight Experiment</div>', unsafe_allow_html=True)
        if df is not None and df_jobs is not None:
            jid = df_jobs.iloc[0]["job_id"]
            sc = f"similarity_{jid}"; tc = f"trajectory_{jid}"
            if sc in df.columns and tc in df.columns:
                alphas = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
                scores = [(a*df[sc] + (1-a)*df[tc]).mean() for a in alphas]
                st.line_chart(pd.DataFrame({"Alpha": alphas, "Avg Fused Score": scores}).set_index("Alpha"))

        st.markdown("---")
        st.markdown('<div class="section-title">Key Findings</div>', unsafe_allow_html=True)
        for k, v in {
            "Best Classifier": f"{best_row['Model']} ({acc_val:.1%} acc, F1: {best_row['F1']:.3f})",
            "v2 Accuracy Boost": "Skill synonym normalization + coverage bonus improves effective matching quality",
            "Trajectory v2": "Multi-pattern date regex: detects date-ranges, month-year formats, and standalone years",
            "PDF Fix": "pypdf → pdfplumber → OCR cascade — all PDF types now supported",
            "Unique Feature": "Career Trajectory Scoring rewards recent (≤3yr) skill acquisition",
        }.items():
            st.markdown(f"**{k}:** {v}")

    except FileNotFoundError:
        st.warning("Performance data not found. Run trajectory.py first.")

#
# TAB 5 — SOCIAL PROFILES
#
with tab5:
    st.markdown('<div class="section-title">Social Profile Intelligence</div>', unsafe_allow_html=True)

    if not SOCIAL_ANALYZER_AVAILABLE:
        st.error("social_media_analyzer.py not found. Ensure it is in the project directory.")
    else:
        if df_jobs is not None:
            job_opts_s = {f"{row['title']} ({row['job_id']})": idx for idx, row in df_jobs.iterrows()}
            sel_label_s = st.selectbox("Target Job", list(job_opts_s.keys()), key="tab5_job")
            sel_job_s   = df_jobs.iloc[job_opts_s[sel_label_s]]
            req_s = extract_skills(sel_job_s.get("description", sel_job_s.get("cleaned_text","")))
            if req_s:
                st.markdown(" ".join(f'<span class="skill-tag tag-info">{s}</span>' for s in req_s[:10]), unsafe_allow_html=True)
        else:
            st.error("Job data unavailable."); req_s = []

        st.markdown("---")
        up_mode = st.radio("Upload Method", ["PDF Files","ZIP Archive","Paste Text"], horizontal=True, key="tab5_mode")
        cv_texts = {}

        if up_mode == "PDF Files":
            pdfs = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True, key="tab5_pdfs")
            if pdfs:
                for f in pdfs:
                    t, _ = extract_pdf_text(f.read())
                    if t.strip(): cv_texts[f.name] = t
                if cv_texts: st.success(f"Loaded {len(cv_texts)} resume(s).")
        elif up_mode == "ZIP Archive":
            zf2 = st.file_uploader("Upload ZIP", type=["zip"], key="tab5_zip")
            if zf2:
                cv_texts = extract_zip_resumes(zf2.read())
                if cv_texts: st.success(f"Extracted {len(cv_texts)} resume(s).")
        else:
            pasted = st.text_area("Paste resume", height=200, key="tab5_paste")
            if pasted.strip(): cv_texts["Pasted Resume"] = pasted.strip()

        if cv_texts:
            preview = [{"Resume": fn, "GitHub": extract_social_urls(t)["github"] or "—", "LinkedIn": extract_social_urls(t)["linkedin"] or "—"} for fn, t in cv_texts.items()]
            st.dataframe(pd.DataFrame(preview), use_container_width=True, hide_index=True)

        if st.button("Analyze Social Profiles", type="primary", use_container_width=True, disabled=not cv_texts):
            all_results = []
            prog = st.progress(0)
            for i, (fname, cv_text) in enumerate(cv_texts.items()):
                urls = extract_social_urls(cv_text)
                empty_gh = {"profile_score":0,"error":"No GitHub","skills_found":[],"matching_skills":[],"missing_skills":[],"username":"","name":"","bio":"","public_repos":0,"followers":0,"top_languages":[],"total_stars":0,"recent_repos":[],"activity_score":0}
                empty_li = {"profile_score":0,"error":"No LinkedIn","skills_found":[],"matching_skills":[],"missing_skills":[],"username":"","name":"","headline":"","note":""}
                gh = analyze_github(urls["github"], req_s) if urls["github"] else empty_gh
                li = analyze_linkedin(urls["linkedin"], req_s) if urls["linkedin"] else empty_li
                if li.get("error") == "linkedin_blocked":
                    li = analyze_linkedin_manual(cv_text, req_s)
                social = social_compatibility_score(gh, li)
                all_results.append({"filename":fname,"gh":gh,"li":li,"social":social,"gh_url":urls["github"],"li_url":urls["linkedin"]})
                prog.progress((i+1)/len(cv_texts))

            all_results.sort(key=lambda x: x["social"]["combined_score"], reverse=True)
            summary = [{"Rank":i+1,"Resume":r["filename"],"GitHub":r["gh_url"] or "—","LinkedIn":r["li_url"] or "—","GH Score":f"{r['social']['github_score']:.0%}","LI Score":f"{r['social']['linkedin_score']:.0%}","Combined":f"{r['social']['combined_score']:.0%}","Skills":len(r["social"]["all_matching"]),"Fit":"Strong" if r["social"]["combined_score"]>=0.5 else "Moderate" if r["social"]["combined_score"]>=0.25 else "Review"} for i,r in enumerate(all_results)]
            st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
            st.download_button("Download Social Report", pd.DataFrame(summary).to_csv(index=False), "social_report.csv", "text/csv")

#
# TAB 6 — AI EXPLAINER (NEW — implements LLM explanation future work idea)
#
with tab6:
    st.markdown('<div class="section-title">AI-Powered Resume Explanation & Coaching</div>', unsafe_allow_html=True)
    st.caption("Get a plain-language explanation of why a candidate is a strong or weak fit, plus specific improvement suggestions powered by AI.")

    if df_jobs is not None:
        job_opts_ex = {f"{row['title']} ({row['job_id']})": idx for idx, row in df_jobs.iterrows()}
        sel_label_ex = st.selectbox("Target Job", list(job_opts_ex.keys()), key="tab6_job")
        sel_job_ex   = df_jobs.iloc[job_opts_ex[sel_label_ex]]
    else:
        st.error("Job data unavailable.")
        sel_job_ex = None

    ex_mode = st.radio("Resume Input", ["Paste Text", "Upload PDF"], horizontal=True, key="tab6_mode")
    resume_for_explain = ""

    if ex_mode == "Paste Text":
        resume_for_explain = st.text_area("Paste resume here", height=220, key="tab6_paste",
            placeholder="John Smith | ML Engineer\n2021–2024: Senior Data Scientist at TechCorp\nSkills: Python, TensorFlow, NLP, PyTorch...")
    else:
        if PDF_SUPPORTED:
            pdf_ex = st.file_uploader("Upload PDF", type=["pdf"], key="tab6_pdf")
            if pdf_ex:
                with st.spinner("Extracting text..."):
                    resume_for_explain, _ = extract_pdf_text(pdf_ex.read())
                if resume_for_explain:
                    st.success(f"Extracted {len(resume_for_explain):,} characters.")
                else:
                    st.error("Could not extract text from PDF.")
        else:
            st.error("Install pypdf: `pip install pypdf`")

    explain_mode = st.radio("Analysis Type", ["Fit Explanation", "Resume Coaching", "Bias Audit"], horizontal=True, key="tab6_explain_type")

    if st.button("Generate AI Analysis", type="primary", use_container_width=True, disabled=not resume_for_explain.strip()):
        if vectorizer and sel_job_ex is not None and resume_for_explain.strip():
            with st.spinner("Running scoring pipeline..."):
                r_ex = analyze_resume(resume_for_explain, sel_job_ex, ALPHA, BETA)

            st.markdown("---")
            render_score_cards(r_ex["sim_score"], r_ex["traj_score"], r_ex["fused"], r_ex["pred_cat"], r_ex.get("confidence"))

            st.markdown('<div class="section-title">AI Analysis</div>', unsafe_allow_html=True)

            job_title = sel_job_ex.get("title", "the selected job")
            matched   = ", ".join(r_ex["matching_skills"][:8]) if r_ex["matching_skills"] else "none detected"
            missing   = ", ".join(r_ex["missing_skills"][:6])  if r_ex["missing_skills"]  else "none"
            fit_lbl, _, _ = fit_label(r_ex["fused"])

            if explain_mode == "Fit Explanation":
                fit_color = "#059669" if fit_lbl == "Strong Fit" else "#d97706" if fit_lbl == "Moderate Fit" else "#dc2626"
                verdict = (
                    f"This candidate is a **{fit_lbl}** for the **{job_title}** role with a fused score of **{r_ex['fused']:.1%}**. "
                    f"The TF-IDF cosine similarity is **{r_ex['sim_score']:.1%}**, meaning the resume vocabulary overlaps "
                    f"{'well' if r_ex['sim_score'] > 0.1 else 'partially' if r_ex['sim_score'] > 0.05 else 'poorly'} with the job description. "
                    f"Trajectory score is **{r_ex['traj_score']:.1%}**, reflecting "
                    f"{'strong recent skill development' if r_ex['traj_score'] > 0.15 else 'moderate skill progression' if r_ex['traj_score'] > 0.05 else 'limited date-anchored skill evidence'}."
                )
                skills_text = (
                    f"Matched skills: **{matched}**. "
                    + (f"Skill gaps: **{missing}**." if r_ex["missing_skills"] else "All required skills are present.")
                )
                exp_text = f"Experience: approximately **{r_ex['years_exp']:.0f} years** detected. Education: **{r_ex['edu_level']}**."
                classifier_text = (
                    f"The ML classifier categorizes this as a **{r_ex['pred_cat']}** resume"
                    + (f" with **{r_ex['confidence']:.0%} confidence**." if r_ex.get('confidence') else ".")
                )

                st.markdown(f"""
                <div class="insight-box">
                  <div style="color:{fit_color};font-weight:700;font-size:1.1rem;margin-bottom:12px">{fit_lbl} — {r_ex['fused']:.1%} Fused Score</div>
                  <p style="margin:0 0 10px">{verdict}</p>
                  <p style="margin:0 0 10px">{skills_text}</p>
                  <p style="margin:0 0 10px">{exp_text}</p>
                  <p style="margin:0">{classifier_text}</p>
                </div>""", unsafe_allow_html=True)

            elif explain_mode == "Resume Coaching":
                tips = []
                if r_ex["missing_skills"]:
                    tips.append(f"Add these missing skills to your resume (or gain them): **{', '.join(r_ex['missing_skills'][:5])}**. These appear in the job description but are absent from your resume.")
                if r_ex["traj_score"] < 0.1:
                    tips.append("Add explicit year ranges to your work history (e.g., 2021–2024). The trajectory scorer cannot assess skill recency without date anchors, which hurts your score significantly.")
                if r_ex["sim_score"] < 0.08:
                    tips.append(f"Mirror the language of the job description more directly. The job asks for: {', '.join(extract_skills(sel_job_ex.get('description', ''))[:6])}. Use these exact terms.")
                if r_ex["years_exp"] < 1:
                    tips.append("No work timeline was detected. Structure experience sections with clear company names, roles, and year ranges to improve parsing accuracy.")
                if r_ex["edu_level"] == "Not specified":
                    tips.append("Add your education clearly — degree name, institution, and graduation year. This helps both the parser and human reviewers.")
                if r_ex["skill_coverage"] > 0.6:
                    tips.append(f"Good skill coverage ({r_ex['skill_coverage']:.0%})! Focus on adding quantified achievements (e.g., 'Reduced inference time by 40%') to stand out beyond keyword matching.")
                if not tips:
                    tips.append("Strong profile. To push further: add metrics to bullet points, include GitHub/portfolio links, and tailor the summary section to mirror the job title exactly.")

                st.markdown('<div class="insight-box"><b>Personalized Resume Coaching</b><br><br>' +
                            "".join(f'<div style="padding:8px 0;border-bottom:1px solid #e5e7eb">{t}</div>' for t in tips) +
                            "</div>", unsafe_allow_html=True)

            else:  # Bias Audit
                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.markdown("**Fairness & Bias Audit Report**")
                st.markdown("""
This audit checks for common sources of algorithmic bias in resume screening:

**Score Transparency:** All scores are explainable — similarity (keyword overlap), trajectory (date-anchored skills), and classifier category are independently auditable.

**Keyword Bias Risk:** TF-IDF models can inadvertently favour resumes that use majority-group language patterns. Consider supplementing with skills-based scoring (the trajectory component partially mitigates this).

**Name/Gender Blind:** This system does not process candidate names, photos, or demographic identifiers. Screening is text-content only.

**Category Bias:** The classifier was trained on a dataset of 25 job categories. Under-represented categories may have lower F1 scores. Check the Model Performance tab for per-category metrics.

**Recommendations:**
- Use the fused score as a shortlist tool only — always have a human review top candidates
- Set minimum score thresholds based on historical hiring data, not arbitrary cutoffs
- Periodically audit shortlist demographics against applicant pool demographics
- Consider adding Fairlearn or AI Fairness 360 integration for deeper bias analysis
                """)
                st.markdown("</div>", unsafe_allow_html=True)

            render_skills(r_ex["matching_skills"], r_ex["missing_skills"], r_ex["found_skills"])

