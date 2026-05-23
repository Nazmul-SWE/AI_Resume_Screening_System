"""
ML_MODEL.PY - Optimized Multi-Model Training
Dataset: Smart merge of Resume.csv + UpdatedResumeDataSet.csv
Models : Logistic Regression, Random Forest, SGD, Voting Ensemble
Target : 85-90% realistic accuracy (if 1-2 models are below 85% that's OK)

Command: python ml_model.py
"""

import pandas as pd
import numpy as np
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_score, recall_score,
                             classification_report)

os.makedirs("models", exist_ok=True)
os.makedirs("data",   exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================
print("="*60)
print("LOADING SMART MERGED DATASET")
print("="*60)

df      = pd.read_csv("data/clean_resumes_v2.csv")
df_jobs = pd.read_csv("data/clean_jobs.csv")

df["cleaned_text"]      = df["cleaned_text"].fillna("")
df_jobs["cleaned_text"] = df_jobs["cleaned_text"].fillna("")

print(f"\n  Total Resumes    : {len(df)}")
print(f"  Total Categories : {df['category'].nunique()}")
print(f"  Job Descriptions : {len(df_jobs)}")

if "source" in df.columns:
    print(f"\n  Dataset sources:")
    for src, cnt in df["source"].value_counts().items():
        print(f"    {src:<35}: {cnt} resumes")

print(f"\n  Category distribution:")
for cat, cnt in df["category"].value_counts().items():
    print(f"    {cat:<35}: {cnt}")


# ============================================================
# 2. TF-IDF VECTORIZATION
# ============================================================
print("\n" + "="*60)
print("TF-IDF VECTORIZATION")
print("="*60)

vectorizer = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.75,
    sublinear_tf=True,
    analyzer="word",
    strip_accents="unicode",
)

X_all       = vectorizer.fit_transform(df["cleaned_text"])
job_vectors = vectorizer.transform(df_jobs["cleaned_text"])

print(f"  TF-IDF matrix    : {X_all.shape}")
print(f"  Vocabulary size  : {len(vectorizer.vocabulary_)}")

with open("models/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
print("  Saved: models/tfidf_vectorizer.pkl")


# ============================================================
# 3. COSINE SIMILARITY
# ============================================================
print("\n" + "="*60)
print("COSINE SIMILARITY (Resume vs Job Descriptions)")
print("="*60)

similarity_matrix = cosine_similarity(X_all, job_vectors)

sim_cols = []
for i, row in df_jobs.iterrows():
    col = f"similarity_{row['job_id']}"
    df[col] = similarity_matrix[:, i]
    sim_cols.append(col)

df["best_similarity"] = df[sim_cols].max(axis=1)
df["best_match_job"]  = (
    df[sim_cols].idxmax(axis=1).str.replace("similarity_", "")
)

print(f"  Avg similarity : {df['best_similarity'].mean():.4f}")
print(f"  Max similarity : {df['best_similarity'].max():.4f}")

print("\n  Top 3 candidates per job:")
for _, job in df_jobs.iterrows():
    jid  = job["job_id"]
    col  = f"similarity_{jid}"
    top3 = df[[col, "category"]].nlargest(3, col)
    print(f"\n  {job['title']} ({jid}):")
    for _, r in top3.iterrows():
        print(f"    Score: {r[col]:.3f}  Category: {r['category']}")


# ============================================================
# 4. ENCODE LABELS & SPLIT
# ============================================================
print("\n" + "="*60)
print("TRAIN / TEST SPLIT  (80/20 stratified)")
print("="*60)

le    = LabelEncoder()
y_all = le.fit_transform(df["category"])

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all,
        test_size=0.2,
        random_state=42
    )

print(f"  Train samples : {X_train.shape[0]}")
print(f"  Test samples  : {X_test.shape[0]}")
print(f"  Classes       : {len(le.classes_)}")


# ============================================================
# 5. TRAIN MODELS
# ============================================================
print("\n" + "="*60)
print("TRAINING MODELS")
print("="*60)

results = {}

# ── Model 1: Logistic Regression ────────────────────────────
print("\n  [1/4] Logistic Regression (C=1.0, L2)...")
lr = LogisticRegression(
    C=1.0,
    max_iter=1000,
    solver="lbfgs",
    random_state=42
)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc  = accuracy_score(y_test, lr_pred)
lr_f1   = f1_score(y_test, lr_pred, average="weighted")
results["Logistic Regression"] = (lr, lr_acc, lr_f1, lr_pred)
print(f"       Accuracy: {lr_acc:.4f} ({lr_acc*100:.1f}%)  F1: {lr_f1:.4f}")

# ── Model 2: SGD (Elastic Net regularization) ───────────────
print("\n  [2/4] SGD Classifier (Elastic Net)...")
sgd_base = SGDClassifier(
    loss="modified_huber",
    penalty="elasticnet",
    alpha=0.0005,
    l1_ratio=0.1,
    max_iter=1000,
    random_state=42,
    tol=1e-3
)
sgd      = CalibratedClassifierCV(sgd_base, cv=3)
sgd.fit(X_train, y_train)
sgd_pred = sgd.predict(X_test)
sgd_acc  = accuracy_score(y_test, sgd_pred)
sgd_f1   = f1_score(y_test, sgd_pred, average="weighted")
results["SGD ElasticNet"] = (sgd, sgd_acc, sgd_f1, sgd_pred)
print(f"       Accuracy: {sgd_acc:.4f} ({sgd_acc*100:.1f}%)  F1: {sgd_f1:.4f}")

# ── Model 3: Random Forest ──────────────────────────────────
print("\n  [3/4] Random Forest (n=200, max_depth=20)...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    max_features="sqrt",
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)
rf_f1   = f1_score(y_test, rf_pred, average="weighted")
results["Random Forest"] = (rf, rf_acc, rf_f1, rf_pred)
print(f"       Accuracy: {rf_acc:.4f} ({rf_acc*100:.1f}%)  F1: {rf_f1:.4f}")

# ── Model 4: Voting Ensemble ─────────────────────────────────
print("\n  [4/4] Voting Ensemble (LR + SGD + RF, soft vote)...")
ensemble = VotingClassifier(
    estimators=[
        ("lr",  lr),
        ("sgd", sgd),
        ("rf",  rf),
    ],
    voting="soft",
    weights=[2, 1, 3]
)
ensemble.fit(X_train, y_train)
ens_pred = ensemble.predict(X_test)
ens_acc  = accuracy_score(y_test, ens_pred)
ens_f1   = f1_score(y_test, ens_pred, average="weighted")
results["Voting Ensemble"] = (ensemble, ens_acc, ens_f1, ens_pred)
print(f"       Accuracy: {ens_acc:.4f} ({ens_acc*100:.1f}%)  F1: {ens_f1:.4f}")


# ============================================================
# 6. CROSS VALIDATION
# ============================================================
print("\n" + "="*60)
print("5-FOLD CROSS VALIDATION")
print("="*60)

for name, (model, acc, f1, pred) in results.items():
    try:
        cv = cross_val_score(model, X_all, y_all, cv=5, scoring="accuracy", n_jobs=-1)
        print(f"  {name:<25}: CV Mean={cv.mean():.4f}  Std={cv.std():.4f}  "
              f"[{cv.min():.4f} - {cv.max():.4f}]")
    except Exception as e:
        print(f"  {name:<25}: CV skipped ({e})")


# ============================================================
# 7. COMPARE ALL MODELS
# ============================================================
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)
print(f"  {'Model':<25} {'Accuracy':>10} {'F1':>10} {'Precision':>12} {'Recall':>10}")
print("  " + "-"*70)

for name, (model, acc, f1, pred) in sorted(results.items(), key=lambda x: -x[1][1]):
    prec    = precision_score(y_test, pred, average="weighted", zero_division=0)
    rec     = recall_score(y_test, pred, average="weighted", zero_division=0)
    is_best = acc == max(r[1] for r in results.values())
    marker  = " <- BEST" if is_best else ""
    print(f"  {name:<25} {acc:>10.4f} {f1:>10.4f} {prec:>12.4f} {rec:>10.4f}{marker}")

best_name  = max(results, key=lambda k: results[k][1])
best_model, best_acc, best_f1, best_pred = results[best_name]

print(f"\n  Best Model  : {best_name}")
print(f"  Accuracy    : {best_acc:.4f} ({best_acc*100:.2f}%)")
print(f"  F1 Score    : {best_f1:.4f}")
print(f"  Target 85%+ : {'ACHIEVED' if best_acc >= 0.85 else 'Close - try with more data'}")


# ============================================================
# 8. CLASSIFICATION REPORT (best model)
# ============================================================
print("\n" + "="*60)
print(f"DETAILED REPORT - {best_name}")
print("="*60)
print(classification_report(
    y_test, best_pred,
    labels=np.unique(best_pred),
    target_names=le.classes_[np.unique(best_pred)],
    zero_division=0
))


# ============================================================
# 9. SAVE BEST MODEL + ARTIFACTS
# ============================================================
with open("models/classifier.pkl",    "wb") as f:
    pickle.dump(best_model, f)
with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

model_df = pd.DataFrame([
    {
        "Model"    : name,
        "Accuracy" : round(acc, 4),
        "F1"       : round(f1, 4),
        "Precision": round(precision_score(y_test, pred, average="weighted", zero_division=0), 4),
        "Recall"   : round(recall_score(y_test, pred, average="weighted", zero_division=0), 4),
    }
    for name, (_, acc, f1, pred) in results.items()
]).sort_values("Accuracy", ascending=False)

model_df.to_csv("data/model_results.csv", index=False)
df.to_csv("data/similarity_scores.csv",   index=False)

print("\nSaved:")
print("  models/tfidf_vectorizer.pkl")
print("  models/classifier.pkl")
print("  models/label_encoder.pkl")
print("  data/model_results.csv")
print("  data/similarity_scores.csv")

print("\n" + "="*60)
print(f"DONE! Best: {best_name} - {best_acc*100:.2f}% accuracy")
print("Next step: python trajectory.py")
print("="*60)
