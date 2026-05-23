"""
DAY 1 - STEP 1: Run this file first to install everything
Command: python setup.py
"""

import subprocess
import sys

packages = [
    "pandas",
    "numpy",
    "scikit-learn",
    "nltk",
    "spacy",
    "streamlit",
    "PyMuPDF",
    "matplotlib",
    "seaborn",
    "openpyxl"
]

print("Installing packages...")
for pkg in packages:
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "--quiet"])
    print(f"  ✓ {pkg}")

# Download NLTK data
import nltk
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("wordnet", quiet=True)
print("  ✓ NLTK data")

# Download spaCy model
subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm", "--quiet"])
print("  ✓ spaCy model")

print("\nAll done! Proceed to step 2.")
