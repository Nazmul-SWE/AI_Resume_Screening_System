"""
Social Media Analyzer — LinkedIn & GitHub Profile Compatibility Scorer
Analyzes public profiles to measure how compatible a candidate is for a job.

No API keys required:
  - GitHub  : uses the public GitHub REST API (unauthenticated, 60 req/hr)
  - LinkedIn: scrapes public profile pages (no login required for public profiles)

Usage:
    from social_media_analyzer import analyze_github, analyze_linkedin, social_score
"""

import re
import json
import time
import warnings
warnings.filterwarnings("ignore")

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False


# ============================================================
# SKILL KEYWORDS (same list used across the project)
# ============================================================
SKILL_KEYWORDS = [
    "python", "java", "javascript", "typescript", "sql", "bash", "scala", "go",
    "rust", "c++", "c#", "ruby", "php", "swift", "kotlin",
    "machine learning", "deep learning", "nlp", "computer vision",
    "tensorflow", "pytorch", "keras", "scikit-learn", "transformers",
    "bert", "llm", "hugging face", "spacy", "nltk",
    "pandas", "numpy", "matplotlib", "seaborn", "tableau",
    "excel", "statistics", "data visualization", "data science",
    "react", "node.js", "html", "css", "django", "flask", "rest api",
    "graphql", "mongodb", "postgresql", "mysql", "redis",
    "aws", "azure", "gcp", "docker", "kubernetes", "git", "linux", "terraform",
    "ci/cd", "devops", "microservices", "agile", "scrum",
    "leadership", "communication", "recruitment", "payroll",
    "accounting", "finance", "banking", "audit",
    "photoshop", "illustrator", "figma", "design", "ui/ux",
    "teaching", "curriculum", "training",
    "sales", "marketing", "crm", "negotiation",
    "healthcare", "nursing", "medical", "clinical",
    "construction", "autocad", "engineering", "mechanical",
]


def extract_skills_from_text(text: str) -> list:
    """Return list of skill keywords found in text."""
    if not isinstance(text, str):
        return []
    text_lower = text.lower()
    return [s for s in SKILL_KEYWORDS if s in text_lower]


# ============================================================
# GITHUB ANALYZER
# ============================================================

def extract_github_username(url_or_username: str) -> str:
    """Extract username from a GitHub URL or return as-is."""
    url_or_username = url_or_username.strip().rstrip("/")
    # Handle full URLs like https://github.com/username
    match = re.search(r"github\.com/([A-Za-z0-9_.-]+)", url_or_username)
    if match:
        return match.group(1)
    # Handle plain username
    if re.match(r"^[A-Za-z0-9_.-]+$", url_or_username):
        return url_or_username
    return ""


def analyze_github(github_input: str, required_skills: list = None) -> dict:
    """
    Analyze a GitHub profile using the public GitHub REST API.

    Returns a dict with:
        username, name, bio, public_repos, followers, following,
        top_languages, skills_found, matching_skills, missing_skills,
        activity_score, profile_score, error
    """
    result = {
        "username": "",
        "name": "",
        "bio": "",
        "public_repos": 0,
        "followers": 0,
        "following": 0,
        "top_languages": [],
        "skills_found": [],
        "matching_skills": [],
        "missing_skills": [],
        "recent_repos": [],
        "total_stars": 0,
        "activity_score": 0.0,
        "profile_score": 0.0,
        "error": None,
    }

    if not REQUESTS_AVAILABLE:
        result["error"] = "requests library not installed. Run: pip install requests"
        return result

    username = extract_github_username(github_input)
    if not username:
        result["error"] = "Invalid GitHub URL or username."
        return result

    result["username"] = username
    headers = {"Accept": "application/vnd.github.v3+json",
               "User-Agent": "ResumeScreener/1.0"}

    # ── Fetch user profile ──
    try:
        resp = requests.get(
            f"https://api.github.com/users/{username}",
            headers=headers, timeout=10
        )
        if resp.status_code == 404:
            result["error"] = f"GitHub user '{username}' not found."
            return result
        if resp.status_code == 403:
            result["error"] = "GitHub API rate limit exceeded. Try again in an hour."
            return result
        if resp.status_code != 200:
            result["error"] = f"GitHub API error: {resp.status_code}"
            return result

        user_data = resp.json()
        result["name"]         = user_data.get("name") or username
        result["bio"]          = user_data.get("bio") or ""
        result["public_repos"] = user_data.get("public_repos", 0)
        result["followers"]    = user_data.get("followers", 0)
        result["following"]    = user_data.get("following", 0)

    except requests.exceptions.ConnectionError:
        result["error"] = "No internet connection or GitHub is unreachable."
        return result
    except Exception as e:
        result["error"] = f"Error fetching GitHub profile: {str(e)}"
        return result

    # ── Fetch repositories ──
    try:
        repos_resp = requests.get(
            f"https://api.github.com/users/{username}/repos",
            headers=headers,
            params={"sort": "updated", "per_page": 30},
            timeout=10
        )
        repos = repos_resp.json() if repos_resp.status_code == 200 else []

        lang_count = {}
        total_stars = 0
        recent_repos = []

        for repo in repos:
            if isinstance(repo, dict):
                lang = repo.get("language")
                if lang:
                    lang_count[lang] = lang_count.get(lang, 0) + 1
                total_stars += repo.get("stargazers_count", 0)
                recent_repos.append({
                    "name":        repo.get("name", ""),
                    "description": repo.get("description") or "",
                    "language":    lang or "Unknown",
                    "stars":       repo.get("stargazers_count", 0),
                    "updated":     repo.get("updated_at", "")[:10],
                })

        # Top 5 languages by repo count
        result["top_languages"] = sorted(lang_count, key=lang_count.get, reverse=True)[:5]
        result["total_stars"]   = total_stars
        result["recent_repos"]  = recent_repos[:10]

    except Exception:
        pass  # Repos are optional; continue with profile data

    # ── Extract skills from bio + repo descriptions + languages ──
    all_text = " ".join([
        result["bio"],
        " ".join(result["top_languages"]),
        " ".join(r.get("description", "") for r in result["recent_repos"]),
    ])
    result["skills_found"] = list(set(extract_skills_from_text(all_text)))

    # ── Match against required skills ──
    if required_skills:
        result["matching_skills"] = [s for s in result["skills_found"] if s in required_skills]
        result["missing_skills"]  = [s for s in required_skills if s not in result["skills_found"]]
    else:
        result["matching_skills"] = result["skills_found"]
        result["missing_skills"]  = []

    # ── Activity score (0–1) ──
    # Based on: repos, followers, stars
    repo_score     = min(result["public_repos"] / 30, 1.0)   # 30+ repos = max
    follower_score = min(result["followers"] / 100, 1.0)      # 100+ followers = max
    star_score     = min(result["total_stars"] / 50, 1.0)     # 50+ stars = max
    result["activity_score"] = round(
        0.5 * repo_score + 0.3 * follower_score + 0.2 * star_score, 4
    )

    # ── Profile score (0–1): skill match + activity ──
    if required_skills:
        skill_match_ratio = len(result["matching_skills"]) / len(required_skills)
    else:
        skill_match_ratio = min(len(result["skills_found"]) / 10, 1.0)

    result["profile_score"] = round(
        0.6 * skill_match_ratio + 0.4 * result["activity_score"], 4
    )

    return result


# ============================================================
# LINKEDIN ANALYZER
# ============================================================

def extract_linkedin_username(url_or_input: str) -> str:
    """Extract LinkedIn username/handle from a URL."""
    url_or_input = url_or_input.strip().rstrip("/")
    match = re.search(r"linkedin\.com/in/([A-Za-z0-9_.-]+)", url_or_input)
    if match:
        return match.group(1)
    # Plain handle
    if re.match(r"^[A-Za-z0-9_.-]+$", url_or_input):
        return url_or_input
    return ""


def analyze_linkedin(linkedin_input: str, required_skills: list = None) -> dict:
    """
    Analyze a LinkedIn public profile by scraping the public page.

    LinkedIn heavily restricts scraping, so this uses a best-effort approach:
    - Fetches the public profile page
    - Extracts name, headline, skills mentioned in the visible HTML
    - Falls back gracefully if blocked

    Returns a dict with:
        username, name, headline, skills_found, matching_skills,
        missing_skills, profile_score, error, note
    """
    result = {
        "username": "",
        "name": "",
        "headline": "",
        "skills_found": [],
        "matching_skills": [],
        "missing_skills": [],
        "profile_score": 0.0,
        "error": None,
        "note": "",
    }

    if not REQUESTS_AVAILABLE:
        result["error"] = "requests library not installed. Run: pip install requests"
        return result

    username = extract_linkedin_username(linkedin_input)
    if not username:
        result["error"] = "Invalid LinkedIn URL or username."
        return result

    result["username"] = username

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    try:
        url = f"https://www.linkedin.com/in/{username}/"
        resp = requests.get(url, headers=headers, timeout=15)

        if resp.status_code == 999 or resp.status_code == 429:
            # LinkedIn blocks automated requests — use manual input fallback
            result["error"] = "linkedin_blocked"
            result["note"] = (
                "LinkedIn blocks automated access. "
                "Please paste the candidate's LinkedIn headline/skills manually below."
            )
            return result

        if resp.status_code == 404:
            result["error"] = f"LinkedIn profile '{username}' not found."
            return result

        if resp.status_code != 200:
            result["error"] = f"LinkedIn returned status {resp.status_code}."
            return result

        html = resp.text

        # ── Parse with BeautifulSoup if available ──
        if BS4_AVAILABLE:
            soup = BeautifulSoup(html, "html.parser")

            # Name
            name_tag = (
                soup.find("h1") or
                soup.find("meta", {"property": "og:title"})
            )
            if name_tag:
                result["name"] = (
                    name_tag.get("content", "") or name_tag.get_text(strip=True)
                )

            # Headline / title
            headline_tag = soup.find("meta", {"property": "og:description"})
            if headline_tag:
                result["headline"] = headline_tag.get("content", "")

            # Extract all visible text for skill matching
            page_text = soup.get_text(separator=" ", strip=True)
        else:
            # Fallback: regex on raw HTML
            page_text = re.sub(r"<[^>]+>", " ", html)
            og_title = re.search(r'og:title.*?content="([^"]+)"', html)
            og_desc  = re.search(r'og:description.*?content="([^"]+)"', html)
            result["name"]     = og_title.group(1) if og_title else username
            result["headline"] = og_desc.group(1)  if og_desc  else ""

        # ── Extract skills from page text ──
        result["skills_found"] = list(set(extract_skills_from_text(page_text)))

        # ── Match against required skills ──
        if required_skills:
            result["matching_skills"] = [s for s in result["skills_found"] if s in required_skills]
            result["missing_skills"]  = [s for s in required_skills if s not in result["skills_found"]]
        else:
            result["matching_skills"] = result["skills_found"]
            result["missing_skills"]  = []

        # ── Profile score ──
        if required_skills:
            skill_match_ratio = len(result["matching_skills"]) / len(required_skills)
        else:
            skill_match_ratio = min(len(result["skills_found"]) / 10, 1.0)

        result["profile_score"] = round(skill_match_ratio, 4)

    except requests.exceptions.ConnectionError:
        result["error"] = "No internet connection or LinkedIn is unreachable."
    except Exception as e:
        result["error"] = f"Error fetching LinkedIn profile: {str(e)}"

    return result


def analyze_linkedin_manual(manual_text: str, required_skills: list = None) -> dict:
    """
    Analyze LinkedIn skills from manually pasted text (headline + skills section).
    Used as fallback when LinkedIn blocks automated scraping.
    """
    result = {
        "username": "manual_input",
        "name": "Candidate",
        "headline": manual_text[:120] if manual_text else "",
        "skills_found": [],
        "matching_skills": [],
        "missing_skills": [],
        "profile_score": 0.0,
        "error": None,
        "note": "Analyzed from manually pasted LinkedIn content.",
    }

    if not manual_text or not manual_text.strip():
        result["error"] = "No text provided."
        return result

    result["skills_found"] = list(set(extract_skills_from_text(manual_text)))

    if required_skills:
        result["matching_skills"] = [s for s in result["skills_found"] if s in required_skills]
        result["missing_skills"]  = [s for s in required_skills if s not in result["skills_found"]]
        skill_match_ratio = len(result["matching_skills"]) / len(required_skills)
    else:
        result["matching_skills"] = result["skills_found"]
        result["missing_skills"]  = []
        skill_match_ratio = min(len(result["skills_found"]) / 10, 1.0)

    result["profile_score"] = round(skill_match_ratio, 4)
    return result


# ============================================================
# COMBINED SOCIAL SCORE
# ============================================================

def social_compatibility_score(
    github_result: dict,
    linkedin_result: dict,
    github_weight: float = 0.5,
    linkedin_weight: float = 0.5,
) -> dict:
    """
    Combine GitHub and LinkedIn scores into a single social compatibility score.

    Returns:
        combined_score  : weighted average (0–1)
        github_score    : GitHub profile score
        linkedin_score  : LinkedIn profile score
        all_skills      : union of skills from both platforms
        skill_coverage  : fraction of required skills covered across both
    """
    gh_score = github_result.get("profile_score", 0.0) if not github_result.get("error") else 0.0
    li_score = linkedin_result.get("profile_score", 0.0) if not linkedin_result.get("error") else 0.0

    # If only one platform is available, use it fully
    if github_result.get("error") and not linkedin_result.get("error"):
        combined = li_score
    elif linkedin_result.get("error") and not github_result.get("error"):
        combined = gh_score
    else:
        combined = github_weight * gh_score + linkedin_weight * li_score

    # Union of skills from both platforms
    gh_skills = set(github_result.get("skills_found", []))
    li_skills = set(linkedin_result.get("skills_found", []))
    all_skills = list(gh_skills | li_skills)

    # Skill coverage across both platforms
    gh_matching = set(github_result.get("matching_skills", []))
    li_matching = set(linkedin_result.get("matching_skills", []))
    all_matching = list(gh_matching | li_matching)

    return {
        "combined_score":  round(combined, 4),
        "github_score":    round(gh_score, 4),
        "linkedin_score":  round(li_score, 4),
        "all_skills":      all_skills,
        "all_matching":    all_matching,
    }


# ============================================================
# URL EXTRACTOR (from resume text)
# ============================================================

def extract_social_urls(resume_text: str) -> dict:
    """
    Extract GitHub and LinkedIn URLs from resume text.
    Returns {"github": url_or_None, "linkedin": url_or_None}
    """
    if not isinstance(resume_text, str):
        return {"github": None, "linkedin": None}

    github_match   = re.search(r"github\.com/([A-Za-z0-9_.-]+)", resume_text, re.IGNORECASE)
    linkedin_match = re.search(r"linkedin\.com/in/([A-Za-z0-9_.-]+)", resume_text, re.IGNORECASE)

    return {
        "github":   f"https://github.com/{github_match.group(1)}"   if github_match   else None,
        "linkedin": f"https://linkedin.com/in/{linkedin_match.group(1)}" if linkedin_match else None,
    }
