"""
DAY 1 - STEP 2: Create sample dataset
Run this to generate a working dataset immediately.
Later you can replace with the real Kaggle dataset.

Command: python create_dataset.py
"""

import pandas as pd
import os

# --------------------------------------------------
# Sample resumes (10 realistic examples)
# --------------------------------------------------
resumes = [
    {
        "id": 1,
        "category": "Data Science",
        "resume_text": """
        John Smith | Python Developer
        Experience:
        2019-2021: Junior Data Analyst at TechCorp - Used Excel, SQL, basic statistics
        2021-2023: Data Scientist at AI Labs - Python, Pandas, Scikit-learn, Machine Learning
        2023-Present: Senior ML Engineer at DataX - Deep Learning, TensorFlow, NLP, Transformers

        Education: B.Sc Computer Science 2019
        Skills: Python, Machine Learning, Deep Learning, TensorFlow, NLP, SQL, Pandas
        """,
        "skills_timeline": [
            {"skill": "SQL", "year": 2019},
            {"skill": "Python", "year": 2021},
            {"skill": "Machine Learning", "year": 2021},
            {"skill": "Deep Learning", "year": 2023},
            {"skill": "NLP", "year": 2023},
            {"skill": "TensorFlow", "year": 2023},
        ]
    },
    {
        "id": 2,
        "category": "Data Science",
        "resume_text": """
        Sara Ahmed | ML Engineer
        Experience:
        2015-2018: IT Support at OldCo - Basic computer tasks
        2018-2020: Web Developer - HTML, CSS, JavaScript
        2020-2022: Data Analyst - Python basics, Excel
        2022-Present: ML Engineer - Scikit-learn, NLP

        Education: B.Sc IT 2015
        Skills: Python, Scikit-learn, NLP, JavaScript, HTML
        """,
        "skills_timeline": [
            {"skill": "HTML", "year": 2018},
            {"skill": "JavaScript", "year": 2018},
            {"skill": "Python", "year": 2020},
            {"skill": "Scikit-learn", "year": 2022},
            {"skill": "NLP", "year": 2022},
        ]
    },
    {
        "id": 3,
        "category": "Data Science",
        "resume_text": """
        Ali Hassan | Data Engineer
        Experience:
        2021-2022: Intern - Python basics
        2022-2023: Junior Data Scientist - Machine Learning, Scikit-learn, Python
        2023-Present: ML Researcher - Deep Learning, TensorFlow, NLP, Transformers, PyTorch

        Education: M.Sc AI 2021
        Skills: Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, NLP
        """,
        "skills_timeline": [
            {"skill": "Python", "year": 2021},
            {"skill": "Machine Learning", "year": 2022},
            {"skill": "Scikit-learn", "year": 2022},
            {"skill": "Deep Learning", "year": 2023},
            {"skill": "TensorFlow", "year": 2023},
            {"skill": "PyTorch", "year": 2023},
            {"skill": "NLP", "year": 2023},
        ]
    },
    {
        "id": 4,
        "category": "Web Developer",
        "resume_text": """
        Maria Garcia | Frontend Developer
        Experience:
        2019-2021: UI Designer - Figma, HTML, CSS
        2021-2023: Frontend Developer - React, JavaScript, Node.js
        2023-Present: Full Stack Developer - React, Node.js, MongoDB, REST API

        Education: B.Sc Software Engineering 2019
        Skills: React, JavaScript, Node.js, HTML, CSS, MongoDB
        """,
        "skills_timeline": [
            {"skill": "HTML", "year": 2019},
            {"skill": "CSS", "year": 2019},
            {"skill": "React", "year": 2021},
            {"skill": "JavaScript", "year": 2021},
            {"skill": "Node.js", "year": 2021},
            {"skill": "MongoDB", "year": 2023},
        ]
    },
    {
        "id": 5,
        "category": "Web Developer",
        "resume_text": """
        Omar Khan | Backend Developer
        Experience:
        2020-2021: Intern Developer - Basic Python, HTML
        2021-2022: Python Developer - Django, REST API
        2022-2024: Backend Engineer - Node.js, PostgreSQL, Docker, AWS

        Education: B.Sc CS 2020
        Skills: Python, Django, Node.js, PostgreSQL, Docker, AWS, REST API
        """,
        "skills_timeline": [
            {"skill": "Python", "year": 2020},
            {"skill": "HTML", "year": 2020},
            {"skill": "Django", "year": 2021},
            {"skill": "Node.js", "year": 2022},
            {"skill": "Docker", "year": 2022},
            {"skill": "AWS", "year": 2022},
        ]
    },
    {
        "id": 6,
        "category": "Data Science",
        "resume_text": """
        Fatima Noor | AI Researcher
        Experience:
        2022-2023: Research Assistant - Python, Statistics, Research papers
        2023-Present: AI Engineer - Machine Learning, Deep Learning, Computer Vision, PyTorch

        Education: M.Sc AI 2022
        Skills: Python, Machine Learning, Deep Learning, Computer Vision, PyTorch, Statistics
        """,
        "skills_timeline": [
            {"skill": "Python", "year": 2022},
            {"skill": "Statistics", "year": 2022},
            {"skill": "Machine Learning", "year": 2023},
            {"skill": "Deep Learning", "year": 2023},
            {"skill": "PyTorch", "year": 2023},
        ]
    },
    {
        "id": 7,
        "category": "HR",
        "resume_text": """
        David Brown | HR Manager
        Experience:
        2015-2018: HR Assistant - Recruiting, Excel, Employee relations
        2018-2021: HR Specialist - Talent acquisition, Payroll, HRIS
        2021-Present: HR Manager - Strategic planning, Compliance, Leadership

        Education: BBA HR Management 2015
        Skills: Recruitment, Payroll, Excel, Leadership, HRIS, Employee Relations
        """,
        "skills_timeline": [
            {"skill": "Recruiting", "year": 2015},
            {"skill": "Excel", "year": 2015},
            {"skill": "Payroll", "year": 2018},
            {"skill": "Leadership", "year": 2021},
        ]
    },
    {
        "id": 8,
        "category": "Data Science",
        "resume_text": """
        Priya Singh | Business Analyst
        Experience:
        2017-2020: Data Entry Clerk - Excel, Word
        2020-2022: Business Analyst - SQL, Tableau, Excel dashboards
        2022-Present: Data Analyst - Python, SQL, Pandas, Matplotlib

        Education: MBA 2017
        Skills: Python, SQL, Tableau, Excel, Pandas, Data Visualization
        """,
        "skills_timeline": [
            {"skill": "Excel", "year": 2017},
            {"skill": "SQL", "year": 2020},
            {"skill": "Tableau", "year": 2020},
            {"skill": "Python", "year": 2022},
            {"skill": "Pandas", "year": 2022},
        ]
    },
    {
        "id": 9,
        "category": "Web Developer",
        "resume_text": """
        James Lee | DevOps Engineer
        Experience:
        2018-2020: System Admin - Linux, Bash, Networking
        2020-2022: DevOps Engineer - Docker, Kubernetes, CI/CD, Jenkins
        2022-Present: Cloud Engineer - AWS, Terraform, Kubernetes, Ansible

        Education: B.Sc Computer Networks 2018
        Skills: Docker, Kubernetes, AWS, Linux, Terraform, CI/CD, Jenkins
        """,
        "skills_timeline": [
            {"skill": "Linux", "year": 2018},
            {"skill": "Docker", "year": 2020},
            {"skill": "Kubernetes", "year": 2020},
            {"skill": "AWS", "year": 2022},
            {"skill": "Terraform", "year": 2022},
        ]
    },
    {
        "id": 10,
        "category": "Data Science",
        "resume_text": """
        Nadia Rahman | NLP Engineer
        Experience:
        2020-2021: Python Tutor - Python teaching
        2021-2022: Data Analyst - Python, Pandas, SQL
        2022-2023: NLP Engineer - NLTK, spaCy, Transformers, BERT
        2023-Present: AI Engineer - LLMs, Fine-tuning, Hugging Face, GPT

        Education: M.Sc Linguistics + CS 2020
        Skills: Python, NLP, NLTK, spaCy, BERT, Transformers, LLMs, Hugging Face
        """,
        "skills_timeline": [
            {"skill": "Python", "year": 2020},
            {"skill": "Pandas", "year": 2021},
            {"skill": "SQL", "year": 2021},
            {"skill": "NLP", "year": 2022},
            {"skill": "BERT", "year": 2022},
            {"skill": "LLMs", "year": 2023},
        ]
    },
]

# --------------------------------------------------
# Sample Job Descriptions
# --------------------------------------------------
job_descriptions = [
    {
        "job_id": "JD001",
        "title": "Senior ML Engineer",
        "description": """
        We are looking for a Senior ML Engineer with strong experience in:
        - Python programming (required)
        - Machine Learning and Deep Learning
        - NLP and Transformers
        - TensorFlow or PyTorch
        - Model deployment and production experience
        Minimum 3 years experience in ML role.
        """
    },
    {
        "job_id": "JD002",
        "title": "Data Analyst",
        "description": """
        Looking for a Data Analyst with skills in:
        - Python or SQL (required)
        - Data visualization (Tableau, Matplotlib)
        - Pandas, NumPy
        - Excel and reporting
        - Statistical analysis
        """
    },
    {
        "job_id": "JD003",
        "title": "Full Stack Web Developer",
        "description": """
        Full Stack Developer needed with:
        - React and JavaScript (required)
        - Node.js and REST APIs
        - Database experience (MongoDB, PostgreSQL)
        - HTML, CSS
        - Docker or cloud experience a plus
        """
    },
]

# --------------------------------------------------
# Save to CSV
# --------------------------------------------------
os.makedirs("data", exist_ok=True)

df_resumes = pd.DataFrame([{
    "id": r["id"],
    "category": r["category"],
    "resume_text": r["resume_text"].strip()
} for r in resumes])

df_jobs = pd.DataFrame(job_descriptions)

# Save skills timeline separately as JSON
import json
timeline_data = {str(r["id"]): r["skills_timeline"] for r in resumes}
with open("data/skills_timeline.json", "w") as f:
    json.dump(timeline_data, f, indent=2)

df_resumes.to_csv("data/resumes.csv", index=False)
df_jobs.to_csv("data/job_descriptions.csv", index=False)

print("Dataset created!")
print(f"  Resumes: {len(df_resumes)} records → data/resumes.csv")
print(f"  Jobs: {len(df_jobs)} records → data/job_descriptions.csv")
print(f"  Skills timeline → data/skills_timeline.json")
print("\nSample data:")
print(df_resumes[["id", "category"]].to_string(index=False))
