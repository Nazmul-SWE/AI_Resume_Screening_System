"""
PREPROCESS_V2.PY - Optimized Smart Merge of Resume.csv + UpdatedResumeDataSet.csv
Strategy:
  - From Resume.csv   : categories with 100+ samples, well-separated topics
  - From UpdatedResumeDataSet.csv : tech-specific categories not in Resume.csv
  - Overlapping categories (HR, Sales, Arts) are UNIFIED under one name
  - Result: ~1800+ resumes, 20 clean categories → target 85-90% accuracy

Command: python preprocess_v2.py
Output:  data/clean_resumes_v2.csv
         data/clean_jobs.csv
"""

import pandas as pd
import numpy as np
import re
import os
import warnings
warnings.filterwarnings("ignore")

os.makedirs("data", exist_ok=True)

# ============================================================
# NLTK SETUP
# ============================================================
USE_NLTK   = False
lemmatizer = None
stop_words = {
    "i","me","my","we","our","you","your","he","him","his","she","her",
    "it","its","they","them","their","what","which","who","this","that",
    "these","those","am","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","a","an","the","and","but",
    "if","or","because","as","of","at","by","for","with","about","into",
    "through","during","before","after","to","from","up","down","in",
    "out","on","off","over","under","then","here","there","when","where",
    "how","all","both","each","more","most","other","some","no","not",
    "only","same","so","than","too","very","can","will","just","should",
    "now","also","may","per","via","etc","using","used","use","work",
    "worked","working","years","year","experience","role","join","s","t",
}

try:
    import nltk
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt",     quiet=True)
    nltk.download("wordnet",   quiet=True)
    from nltk.corpus import stopwords as nltk_sw
    from nltk.stem import WordNetLemmatizer
    stop_words = set(nltk_sw.words("english"))
    lemmatizer = WordNetLemmatizer()
    USE_NLTK   = True
    print("  NLTK loaded successfully")
except Exception:
    print("  Using built-in stopwords (fine)")


def simple_tokenize(text):
    return re.findall(r"[a-z][a-z0-9+#.]*", text.lower())

def tokenize(text):
    if USE_NLTK:
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text)
        except Exception:
            pass
    return simple_tokenize(text)


# ============================================================
# TEXT CLEANING
# ============================================================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\S+@\S+",             " ", text)
    text = re.sub(r"http\S+|www\S+",      " ", text)
    text = re.sub(r"\+?\d[\d\-\s]{7,}\d", " ", text)
    text = re.sub(r"[^a-z0-9\s]",         " ", text)
    text = re.sub(r"\s+",                 " ", text).strip()
    return text

def remove_stopwords(text):
    tokens   = simple_tokenize(text)
    filtered = [w for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(filtered)

def lemmatize_text(text):
    if not USE_NLTK or lemmatizer is None:
        return text
    tokens = simple_tokenize(text)
    return " ".join(lemmatizer.lemmatize(w) for w in tokens)

def full_preprocess(text):
    text = clean_text(text)
    text = remove_stopwords(text)
    text = lemmatize_text(text)
    return text


# ============================================================
# 1. LOAD DATASET 1 — Resume.csv
#    Strategy: pick categories with 100+ samples, clear distinct topics
#    Avoid: BPO (22), AUTOMOBILE (36), AGRICULTURE (63) — too few
# ============================================================
print("\n" + "="*60)
print("LOADING DATASET 1: Resume.csv")
print("="*60)

# These categories are well-represented (100-120 each) and distinct
CATS_DS1 = {
    # Original name          →  unified label
    "INFORMATION-TECHNOLOGY" : "Information Technology",
    "ENGINEERING"            : "Engineering",
    "BUSINESS-DEVELOPMENT"   : "Business Development",
    "FINANCE"                : "Finance",
    "HEALTHCARE"             : "Healthcare",
    "BANKING"                : "Banking",
    "CONSULTANT"             : "Consulting",
    "HR"                     : "HR",
    "SALES"                  : "Sales",
    "TEACHER"                : "Teaching",
    "DESIGNER"               : "Design",
    "ARTS"                   : "Arts",
    "ADVOCATE"               : "Advocate",
    "FITNESS"                : "Health and Fitness",
    "ACCOUNTANT"             : "Accounting",
}

df1 = pd.read_csv("Resume.csv")
df1 = df1.rename(columns={"Resume_str": "resume_text", "Category": "category_raw"})
df1 = df1[df1["category_raw"].isin(CATS_DS1.keys())].copy()
df1["category"] = df1["category_raw"].map(CATS_DS1)
df1["source"]   = "Resume.csv"
df1 = df1[["category", "resume_text", "source"]]

print(f"\n  Selected {len(df1)} resumes from {df1['category'].nunique()} categories")
for cat, cnt in df1["category"].value_counts().items():
    print(f"    {cat:<35}: {cnt}")


# ============================================================
# 2. LOAD DATASET 2 — UpdatedResumeDataSet.csv
#    Strategy: pick TECH categories NOT already covered by DS1
#    Also unify overlapping ones (HR, Sales, Arts)
# ============================================================
print("\n" + "="*60)
print("LOADING DATASET 2: UpdatedResumeDataSet.csv")
print("="*60)

CATS_DS2 = {
    # Original name              →  unified label
    "Data Science"               : "Data Science",
    "Python Developer"           : "Python Developer",
    "Java Developer"             : "Java Developer",
    "Web Designing"              : "Web Design and Development",
    "DevOps Engineer"            : "DevOps",
    "Testing"                    : "Software Testing",
    "Automation Testing"         : "Software Testing",   # merge with Testing
    "Database"                   : "Database",
    "ETL Developer"              : "Data Engineering",
    "Hadoop"                     : "Data Engineering",   # merge with ETL
    "Blockchain"                 : "Blockchain",
    "Network Security Engineer"  : "Network Security",
    "Business Analyst"           : "Business Analysis",
    # Overlapping with DS1 → unified labels
    "HR"                         : "HR",
    "Sales"                      : "Sales",
    "Arts"                       : "Arts",
    "Health and fitness"         : "Health and Fitness",
    "Advocate"                   : "Advocate",
}

df2 = pd.read_csv("UpdatedResumeDataSet.csv")
df2 = df2.rename(columns={"Resume": "resume_text", "Category": "category_raw"})
df2 = df2[df2["category_raw"].isin(CATS_DS2.keys())].copy()
df2["category"] = df2["category_raw"].map(CATS_DS2)
df2["source"]   = "UpdatedResumeDataSet.csv"
df2 = df2[["category", "resume_text", "source"]]

print(f"\n  Selected {len(df2)} resumes from {df2['category'].nunique()} categories")
for cat, cnt in df2["category"].value_counts().items():
    print(f"    {cat:<35}: {cnt}")


# ============================================================
# 3. COMBINE — smart balance
#    For categories that exist in BOTH datasets, we keep all from both
#    (HR, Sales, Arts) — they'll have more samples = better learning
# ============================================================
print("\n" + "="*60)
print("COMBINING DATASETS")
print("="*60)

df = pd.concat([df1, df2], ignore_index=True)
df = df.dropna(subset=["resume_text", "category"])
df = df[df["resume_text"].str.len() > 100]  # remove very short resumes
df = df.reset_index(drop=True)
df["id"] = df.index

print(f"\n  Combined total   : {len(df)} resumes")
print(f"  Total categories : {df['category'].nunique()}")
print(f"\n  Category breakdown:")
for cat, cnt in df["category"].value_counts().items():
    bar = "█" * (cnt // 5)
    print(f"    {cat:<35}: {cnt:>4}  {bar}")

# Remove categories with fewer than 20 samples (too little to learn)
cat_counts = df["category"].value_counts()
small_cats = cat_counts[cat_counts < 20].index.tolist()
if small_cats:
    print(f"\n  Dropping under-represented categories: {small_cats}")
    df = df[~df["category"].isin(small_cats)]

print(f"\n  Final: {len(df)} resumes, {df['category'].nunique()} categories")
print(f"  Sources: {df['source'].value_counts().to_dict()}")


# ============================================================
# 4. SKILL EXTRACTION
# ============================================================
SKILL_KEYWORDS = [
    "python","java","javascript","sql","bash","scala","r","c++","golang",
    "kotlin","php","swift","ruby","typescript","rust",
    "machine learning","deep learning","nlp","computer vision",
    "tensorflow","pytorch","keras","scikit-learn","transformers",
    "bert","llm","hugging face","spacy","nltk","xgboost","random forest",
    "neural network","data science","artificial intelligence",
    "pandas","numpy","matplotlib","seaborn","tableau","excel",
    "statistics","data visualization","power bi","spark","hadoop",
    "etl","airflow","kafka","databricks",
    "react","node.js","html","css","django","flask","rest api",
    "mongodb","postgresql","mysql","oracle","redis","elasticsearch",
    "aws","docker","kubernetes","git","linux","terraform","azure","gcp",
    "jenkins","ci/cd","devops","ansible","puppet",
    "cybersecurity","penetration testing","network security","firewall",
    "encryption","blockchain","solidity","ethereum","smart contract",
    "leadership","communication","recruitment","payroll","hris",
    "accounting","finance","banking","audit","tax",
    "photoshop","illustrator","figma","ux","ui","design",
    "teaching","curriculum","training","coaching",
    "sales","marketing","crm","negotiation","b2b",
    "healthcare","nursing","medical","clinical","patient care",
    "selenium","junit","testing","automation testing","qa",
    "sap","erp","business analysis","project management","agile","scrum",
]

def extract_skills(text):
    text_lower = text.lower()
    return [skill for skill in SKILL_KEYWORDS if skill in text_lower]

def count_years_experience(text):
    years = re.findall(r"\b(20\d{2}|19\d{2})\b", text)
    years = [int(y) for y in years]
    if len(years) >= 2:
        return max(years) - min(years)
    match = re.search(r"(\d+)\s+years?\s+of", text.lower())
    if match:
        return int(match.group(1))
    return 0


# ============================================================
# 5. APPLY PREPROCESSING
# ============================================================
print("\n" + "="*60)
print("PREPROCESSING TEXT")
print("="*60)

print("  Cleaning text...")
df["cleaned_text"]     = df["resume_text"].apply(full_preprocess)
print("  Extracting skills...")
df["skills_found"]     = df["resume_text"].apply(extract_skills)
df["skill_count"]      = df["skills_found"].apply(len)
print("  Counting experience...")
df["years_experience"] = df["resume_text"].apply(count_years_experience)

# Drop rows with empty cleaned text
df = df[df["cleaned_text"].str.len() > 20].reset_index(drop=True)

print(f"  Done! {len(df)} clean resumes")
print(f"  Avg skills/resume  : {df['skill_count'].mean():.1f}")
print(f"  Avg experience yrs : {df['years_experience'].mean():.1f}")


# ============================================================
# 6. JOB DESCRIPTIONS (kept from original, same format)
# ============================================================
df_jobs = pd.DataFrame([
    {
        "job_id":      "JD001",
        "title":       "Senior ML / Data Science Engineer",
        "description": "Python Machine Learning Deep Learning NLP TensorFlow "
                       "PyTorch transformers scikit-learn neural network bert "
                       "llm data science artificial intelligence pandas numpy"
    },
    {
        "job_id":      "JD002",
        "title":       "Data Analyst / Business Analyst",
        "description": "Python SQL data visualization pandas numpy tableau "
                       "excel statistics power bi reporting analysis database "
                       "business analyst ETL hadoop spark"
    },
    {
        "job_id":      "JD003",
        "title":       "Full Stack / Web Developer",
        "description": "React JavaScript Node.js HTML CSS MongoDB PostgreSQL "
                       "REST API docker git django flask Java Python web "
                       "designing DevOps kubernetes"
    },
    {
        "job_id":      "JD004",
        "title":       "DevOps / Cloud Engineer",
        "description": "Docker Kubernetes AWS Azure GCP Terraform CI/CD Jenkins "
                       "Linux Ansible Git DevOps cloud infrastructure automation"
    },
    {
        "job_id":      "JD005",
        "title":       "HR / Recruitment Specialist",
        "description": "Recruitment talent acquisition HR payroll HRIS employee "
                       "relations leadership training onboarding performance management"
    },
])

df_jobs["cleaned_text"]    = df_jobs["description"].apply(full_preprocess)
df_jobs["required_skills"] = df_jobs["description"].apply(extract_skills)
df_jobs.to_csv("data/clean_jobs.csv", index=False)
df_jobs.to_csv("data/job_descriptions.csv", index=False)
print(f"\n  {len(df_jobs)} job descriptions ready")


# ============================================================
# 7. SAVE
# ============================================================
df.to_csv("data/clean_resumes_v2.csv", index=False)

print("\n" + "="*60)
print("PREPROCESSING V2 COMPLETE")
print("="*60)
print(f"  Total resumes    : {len(df)}")
print(f"  Total categories : {df['category'].nunique()}")
print(f"  Saved: data/clean_resumes_v2.csv")
print(f"  Saved: data/clean_jobs.csv")
print("\n  Next: python ml_model_v2.py")
print("="*60)
