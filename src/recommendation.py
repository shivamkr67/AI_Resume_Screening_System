"""Recommendation and resume-strength analysis utilities."""

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

try:
    from .matching import rank_resumes, score_resume_against_job
    from .preprocessing import extract_keywords, extract_skills, extract_years_of_experience
except ImportError:  # pragma: no cover
    from matching import rank_resumes, score_resume_against_job  # type: ignore
    from preprocessing import extract_keywords, extract_skills, extract_years_of_experience  # type: ignore


def detect_missing_skills(resume_text: str, job_description: str) -> list[str]:
    """Return skills present in the JD but absent in the resume."""

    return sorted(set(extract_skills(job_description)) - set(extract_skills(resume_text)))


def generate_skill_suggestions(missing_skills: Iterable[str]) -> list[str]:
    """Convert missing skills into concise learning suggestions."""

    suggestions = []
    for skill in missing_skills:
        suggestions.append(f"Candidate should learn {skill}")
        suggestions.append(f"Candidate lacks {skill}")
    return suggestions


def resume_strength_analysis(resume_text: str) -> dict[str, object]:
    """Score resume strength using recruiter-facing content signals."""

    text = resume_text.lower()
    skills = extract_skills(resume_text)
    keywords = extract_keywords(resume_text, top_n=40)
    years = extract_years_of_experience(resume_text)

    signals = {
        "contact_info": bool(re.search(r"\S+@\S+|\+?\d[\d\s().-]{7,}\d", resume_text)),
        "skills_depth": len(skills) >= 8,
        "project_impact": any(word in text for word in ("built", "developed", "deployed", "improved", "optimized")),
        "metrics": bool(re.search(r"\b\d+%|\b\d+x\b|\b\d+\s*(?:users|records|requests|models|apis)\b", text)),
        "experience": years > 0 or "internship" in text or "experience" in text,
        "education": any(word in text for word in ("b.tech", "bachelor", "master", "computer science", "engineering")),
        "keyword_diversity": len(keywords) >= 25,
    }

    weights = {
        "contact_info": 10,
        "skills_depth": 20,
        "project_impact": 20,
        "metrics": 15,
        "experience": 15,
        "education": 10,
        "keyword_diversity": 10,
    }
    score = sum(weights[name] for name, present in signals.items() if present)

    warnings = []
    if not signals["metrics"]:
        warnings.append("Add measurable impact such as accuracy, latency, revenue, users, or time saved.")
    if not signals["project_impact"]:
        warnings.append("Use action verbs and project outcomes to make recruiter screening easier.")
    if not signals["skills_depth"]:
        warnings.append("Add a compact skills section with role-relevant tools and frameworks.")
    if not signals["keyword_diversity"]:
        warnings.append("Include more job-specific keywords from the target description.")

    if score >= 80:
        grade = "Excellent"
    elif score >= 65:
        grade = "Good"
    elif score >= 45:
        grade = "Average"
    else:
        grade = "Needs Improvement"

    return {
        "strength_score": score,
        "grade": grade,
        "signals": signals,
        "skills_found": skills,
        "years_of_experience": years,
        "suggestions": warnings,
    }


def candidate_recommendation(candidate_name: str, resume_text: str, job_description: str) -> dict[str, object]:
    """Generate screening decision and improvement suggestions for a candidate."""

    match = score_resume_against_job(candidate_name, resume_text, job_description)
    strength = resume_strength_analysis(resume_text)
    missing_skills = match["missing_skills"]
    suggestions = generate_skill_suggestions(missing_skills)
    suggestions.extend(strength["suggestions"])

    decision = "Suitable Candidate" if float(match["match_score"]) >= 50 else "Not Suitable Candidate"

    return {
        "candidate_name": candidate_name,
        "decision": decision,
        "match": match,
        "strength": strength,
        "missing_skills": missing_skills,
        "suggestions": suggestions[:12],
    }


def recommend_jobs_for_resume(
    resume_text: str,
    job_descriptions: Iterable[dict[str, str]],
    top_n: int = 5,
) -> pd.DataFrame:
    """Rank job descriptions for one candidate resume."""

    pseudo_resume = [{"name": "Candidate", "text": resume_text}]
    rows = []
    for job in job_descriptions:
        ranking = rank_resumes(pseudo_resume, job.get("description", ""))
        if ranking.empty:
            continue
        row = ranking.iloc[0].to_dict()
        row["job_title"] = job.get("title", "Untitled Role")
        row["company"] = job.get("company", "Sample Company")
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.sort_values("match_score", ascending=False).head(top_n).reset_index(drop=True)
