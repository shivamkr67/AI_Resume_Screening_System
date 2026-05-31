"""Resume-to-job matching engine using TF-IDF and cosine similarity."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .preprocessing import (
        analyze_job_description,
        extract_keywords,
        extract_skills,
        extract_years_of_experience,
        preprocess_text,
    )
except ImportError:  # pragma: no cover - supports direct script execution
    from preprocessing import (  # type: ignore
        analyze_job_description,
        extract_keywords,
        extract_skills,
        extract_years_of_experience,
        preprocess_text,
    )


RANKING_COLUMNS = [
    "candidate_name",
    "match_score",
    "text_similarity",
    "skill_match_percentage",
    "keyword_match_percentage",
    "matched_skills",
    "missing_skills",
    "resume_skills",
    "job_keywords",
    "resume_keywords",
    "years_of_experience",
]


def calculate_tfidf_similarity(resume_text: str, job_description: str) -> float:
    """Calculate cosine similarity between resume and JD TF-IDF vectors."""

    if not resume_text.strip() or not job_description.strip():
        return 0.0

    documents = [preprocess_text(resume_text), preprocess_text(job_description)]
    if not any(documents):
        return 0.0

    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        matrix = vectorizer.fit_transform(documents)
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except ValueError:
        return 0.0


def _percentage(overlap: Iterable[str], required: Iterable[str]) -> float:
    required_set = set(required)
    if not required_set:
        return 0.0
    return round((len(set(overlap)) / len(required_set)) * 100, 2)


def score_resume_against_job(
    candidate_name: str,
    resume_text: str,
    job_description: str,
    text_weight: float = 0.35,
    skill_weight: float = 0.45,
    keyword_weight: float = 0.20,
) -> dict[str, object]:
    """Score one resume against one job description."""

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)
    matched_skills = sorted(set(resume_skills) & set(job_skills))
    missing_skills = sorted(set(job_skills) - set(resume_skills))

    resume_keywords = extract_keywords(resume_text, top_n=30)
    job_keywords = extract_keywords(job_description, top_n=30)
    matched_keywords = sorted(set(resume_keywords) & set(job_keywords))

    text_similarity = round(calculate_tfidf_similarity(resume_text, job_description) * 100, 2)
    skill_match = _percentage(matched_skills, job_skills)
    keyword_match = _percentage(matched_keywords, job_keywords)

    match_score = round(
        (text_similarity * text_weight)
        + (skill_match * skill_weight)
        + (keyword_match * keyword_weight),
        2,
    )

    return {
        "candidate_name": candidate_name,
        "match_score": match_score,
        "text_similarity": text_similarity,
        "skill_match_percentage": skill_match,
        "keyword_match_percentage": keyword_match,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "resume_skills": resume_skills,
        "job_keywords": job_keywords,
        "resume_keywords": resume_keywords,
        "years_of_experience": extract_years_of_experience(resume_text),
    }


def rank_resumes(
    resumes: Iterable[dict[str, str]],
    job_description: str,
) -> pd.DataFrame:
    """Rank multiple resumes for a job description."""

    rows = [
        score_resume_against_job(
            candidate_name=resume.get("name", "Candidate"),
            resume_text=resume.get("text", ""),
            job_description=job_description,
        )
        for resume in resumes
        if resume.get("text", "").strip()
    ]

    if not rows:
        return pd.DataFrame(columns=RANKING_COLUMNS)

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["match_score", "skill_match_percentage", "text_similarity"],
        ascending=False,
    ).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    df["recommendation"] = df["match_score"].apply(shortlist_label)
    return df


def shortlist_label(match_score: float) -> str:
    """Recruiter-facing recommendation label."""

    if match_score >= 65:
        return "Strong Shortlist"
    if match_score >= 50:
        return "Review"
    return "Not Suitable"


def analyze_candidate_pool(resumes: Iterable[dict[str, str]], job_description: str) -> dict[str, object]:
    """Return ranking plus job analysis for a candidate pool."""

    ranking = rank_resumes(resumes, job_description)
    return {
        "job_analysis": analyze_job_description(job_description),
        "ranking": ranking,
        "total_candidates": len(ranking),
        "shortlisted_candidates": int((ranking["match_score"] >= 50).sum()) if not ranking.empty else 0,
    }
