from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from matching import analyze_candidate_pool, rank_resumes  # noqa: E402
from parser import ParsedDocument, load_documents_from_folder, parse_document, parse_documents  # noqa: E402
from preprocessing import analyze_job_description, categorize_skills, extract_skills  # noqa: E402
from recommendation import candidate_recommendation, recommend_jobs_for_resume, resume_strength_analysis  # noqa: E402
from train import MODEL_PATH, load_model, predict_suitability, train_models  # noqa: E402
from visualization import (  # noqa: E402
    candidate_ranking_chart,
    match_score_comparison_chart,
    model_performance_chart,
    skill_distribution_chart,
    top_skills_chart,
)


st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    :root {
        --primary: #1f7a8c;
        --accent: #f4a261;
        --ink: #182026;
        --muted: #60717a;
        --line: #d8e2e7;
        --surface: #f7fafb;
    }
    .main .block-container {
        padding-top: 1.2rem;
        max-width: 1260px;
    }
    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: 0;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 0.7rem 0.85rem;
    }
    .section-band {
        border: 1px solid var(--line);
        background: var(--surface);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin: 0.35rem 0 1rem 0;
    }
    .decision-strong {
        color: #116149;
        font-weight: 700;
    }
    .decision-review {
        color: #8a5a00;
        font-weight: 700;
    }
    .decision-low {
        color: #9c2f2f;
        font-weight: 700;
    }
    .small-muted {
        color: var(--muted);
        font-size: 0.9rem;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_sample_jobs() -> list[dict[str, str]]:
    path = ROOT / "data" / "sample_job_descriptions.csv"
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict(orient="records")


def parsed_to_dicts(documents: list[ParsedDocument]) -> list[dict[str, str]]:
    return [
        {"name": document.name, "text": document.text, "source": document.source}
        for document in documents
    ]


@st.cache_data(show_spinner=False)
def load_sample_resumes() -> list[dict[str, str]]:
    documents = load_documents_from_folder(ROOT / "resumes", source="sample")
    return parsed_to_dicts(documents)


@st.cache_data(show_spinner=False)
def load_default_job_text() -> str:
    path = ROOT / "job_descriptions" / "ai_ml_engineer_jd.txt"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def initialize_state() -> None:
    if "resumes" not in st.session_state:
        st.session_state.resumes = load_sample_resumes()
    if "job_text" not in st.session_state:
        st.session_state.job_text = load_default_job_text()
    if "ranking" not in st.session_state:
        st.session_state.ranking = pd.DataFrame()
    if "job_analysis" not in st.session_state:
        st.session_state.job_analysis = analyze_job_description(st.session_state.job_text)


def refresh_ranking() -> pd.DataFrame:
    ranking = rank_resumes(st.session_state.resumes, st.session_state.job_text)
    st.session_state.ranking = ranking
    st.session_state.job_analysis = analyze_job_description(st.session_state.job_text)
    return ranking


def get_ranking() -> pd.DataFrame:
    if st.session_state.ranking.empty and st.session_state.resumes and st.session_state.job_text:
        return refresh_ranking()
    return st.session_state.ranking


def render_chart(fig) -> None:
    if hasattr(fig, "to_plotly_json"):
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.pyplot(fig, use_container_width=True)


def display_page_title(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f"<div class='small-muted'>{subtitle}</div>", unsafe_allow_html=True)


def format_list(values: list[str], limit: int = 8) -> str:
    if not values:
        return "None"
    display = values[:limit]
    suffix = "" if len(values) <= limit else f" +{len(values) - limit} more"
    return ", ".join(display) + suffix


def dataframe_for_export(ranking: pd.DataFrame) -> pd.DataFrame:
    export = ranking.copy()
    for column in ["matched_skills", "missing_skills", "resume_skills", "job_keywords", "resume_keywords"]:
        if column in export.columns:
            export[column] = export[column].apply(lambda values: ", ".join(values) if isinstance(values, list) else values)
    return export


def read_model_metrics() -> pd.DataFrame:
    path = ROOT / "models" / "model_metrics.csv"
    if path.exists():
        return pd.read_csv(path)
    bundle = load_model(MODEL_PATH)
    if bundle:
        return pd.DataFrame(bundle.get("metrics", []))
    return pd.DataFrame()


def sidebar() -> str:
    st.sidebar.title("Recruiter Console")
    page = st.sidebar.radio(
        "Workspace",
        [
            "Home",
            "Resume Upload",
            "Job Description Upload",
            "Candidate Ranking",
            "Analytics Dashboard",
            "Recommendations",
            "Results Page",
        ],
    )

    st.sidebar.divider()
    if st.sidebar.button("Run Screening", use_container_width=True):
        refresh_ranking()
        st.sidebar.success("Ranking refreshed.")

    if st.sidebar.button("Train ML Models", use_container_width=True):
        with st.sidebar:
            with st.spinner("Training classifiers..."):
                _, metrics = train_models()
            st.success("Model trained.")
            st.dataframe(metrics, use_container_width=True)

    st.sidebar.caption(f"Model: {'trained' if MODEL_PATH.exists() else 'heuristic fallback'}")
    return page


def home_page() -> None:
    display_page_title(
        "AI Resume Screening & Job Matching System",
        "NLP pipeline for resume parsing, skill extraction, TF-IDF ranking, candidate recommendations, and ML suitability prediction.",
    )
    ranking = get_ranking()
    top_candidate = ranking.iloc[0]["candidate_name"] if not ranking.empty else "None"
    avg_score = ranking["match_score"].mean() if not ranking.empty else 0
    job_skills = st.session_state.job_analysis.get("required_skills", [])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Candidates", len(st.session_state.resumes))
    col2.metric("Avg Match", f"{avg_score:.1f}")
    col3.metric("Required Skills", len(job_skills))
    col4.metric("Top Candidate", str(top_candidate))

    st.markdown("<div class='section-band'>Candidate pool snapshot</div>", unsafe_allow_html=True)
    if not ranking.empty:
        st.dataframe(
            ranking[["rank", "candidate_name", "match_score", "skill_match_percentage", "recommendation"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Upload resumes and add a job description to generate rankings.")

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        render_chart(candidate_ranking_chart(ranking))
    with col_b:
        render_chart(top_skills_chart(job_skills, "Required Skill Mix"))


def resume_upload_page() -> None:
    display_page_title("Resume Upload", "Upload PDF, DOCX, or TXT resumes and extract normalized text automatically.")

    uploaded_files = st.file_uploader(
        "Resume files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    col1, col2 = st.columns([1, 1])
    if col1.button("Use Uploaded Resumes", use_container_width=True, disabled=not uploaded_files):
        try:
            st.session_state.resumes = parsed_to_dicts(parse_documents(uploaded_files, source="upload"))
            st.session_state.ranking = pd.DataFrame()
            st.success(f"Loaded {len(st.session_state.resumes)} resumes.")
        except Exception as exc:
            st.error(f"Could not parse uploads: {exc}")

    if col2.button("Load Sample Resumes", use_container_width=True):
        st.session_state.resumes = load_sample_resumes()
        st.session_state.ranking = pd.DataFrame()
        st.success("Sample resumes loaded.")

    st.subheader("Parsed Resumes")
    if st.session_state.resumes:
        preview = pd.DataFrame(
            {
                "candidate_name": resume["name"],
                "source": resume.get("source", "upload"),
                "words": len(resume["text"].split()),
                "skills": format_list(extract_skills(resume["text"]), limit=6),
            }
            for resume in st.session_state.resumes
        )
        st.dataframe(preview, use_container_width=True, hide_index=True)
    else:
        st.info("No resumes loaded.")


def job_description_page() -> None:
    display_page_title("Job Description Upload", "Paste or upload a role description for NLP requirement extraction.")

    uploaded_jd = st.file_uploader("Job description file", type=["pdf", "docx", "txt"])
    if uploaded_jd is not None:
        try:
            document = parse_document(uploaded_jd, source="upload")
            st.session_state.job_text = document.text
            st.session_state.ranking = pd.DataFrame()
            st.success(f"Loaded {document.name}.")
        except Exception as exc:
            st.error(f"Could not parse job description: {exc}")

    st.session_state.job_text = st.text_area(
        "Job description",
        value=st.session_state.job_text,
        height=260,
    )
    st.session_state.job_analysis = analyze_job_description(st.session_state.job_text)

    col1, col2 = st.columns([1, 1])
    sample_jobs = load_sample_jobs()
    selected_sample = col1.selectbox(
        "Sample role",
        [job["title"] for job in sample_jobs] if sample_jobs else [],
    )
    if col2.button("Load Selected Role", use_container_width=True, disabled=not sample_jobs):
        selected = next(job for job in sample_jobs if job["title"] == selected_sample)
        st.session_state.job_text = selected["description"]
        st.session_state.ranking = pd.DataFrame()
        st.rerun()

    analysis = st.session_state.job_analysis
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Skills", len(analysis["required_skills"]))
    col_b.metric("Experience Signals", len(analysis["experience_keywords"]))
    col_c.metric("Education Signals", len(analysis["education_requirements"]))

    st.subheader("Extracted Requirements")
    st.write("Required skills:", format_list(analysis["required_skills"], limit=20))
    st.write("Experience:", format_list(analysis["experience_keywords"], limit=12))
    st.write("Education:", format_list(analysis["education_requirements"], limit=12))


def candidate_ranking_page() -> None:
    display_page_title("Candidate Ranking", "TF-IDF, cosine similarity, skill overlap, and keyword matching ranked together.")

    if st.button("Refresh Ranking", use_container_width=True):
        refresh_ranking()

    ranking = get_ranking()
    if ranking.empty:
        st.warning("Add resumes and a job description first.")
        return

    table = ranking[
        [
            "rank",
            "candidate_name",
            "match_score",
            "text_similarity",
            "skill_match_percentage",
            "keyword_match_percentage",
            "recommendation",
        ]
    ]
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Ranking CSV",
        dataframe_for_export(ranking).to_csv(index=False),
        file_name="candidate_rankings.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.subheader("Candidate Details")
    for _, row in ranking.iterrows():
        with st.expander(f"#{row['rank']} {row['candidate_name']} - {row['match_score']}"):
            st.write("Matched skills:", format_list(row["matched_skills"], limit=20))
            st.write("Missing skills:", format_list(row["missing_skills"], limit=20))
            candidate = next((resume for resume in st.session_state.resumes if resume["name"] == row["candidate_name"]), None)
            if candidate:
                prediction = predict_suitability(candidate["text"], st.session_state.job_text)
                st.write("ML prediction:", prediction["prediction"])
                if prediction["model"] != "Unavailable":
                    st.write("Probability:", f"{prediction['probability']}% via {prediction['model']}")


def analytics_dashboard_page() -> None:
    display_page_title("Analytics Dashboard", "Charts for ranking, skill distribution, score comparison, and model performance.")

    ranking = get_ranking()
    if ranking.empty:
        st.warning("Run screening to populate analytics.")
        return

    col1, col2 = st.columns(2)
    with col1:
        render_chart(candidate_ranking_chart(ranking))
    with col2:
        render_chart(match_score_comparison_chart(ranking))

    col3, col4 = st.columns(2)
    with col3:
        render_chart(skill_distribution_chart(ranking["resume_skills"]))
    with col4:
        render_chart(top_skills_chart(st.session_state.job_analysis["required_skills"], "Top Required Skills"))

    metrics = read_model_metrics()
    if not metrics.empty:
        render_chart(model_performance_chart(metrics))
    else:
        st.info("Train ML models from the sidebar to show performance comparison.")


def recommendations_page() -> None:
    display_page_title("Recommendations", "Candidate improvement suggestions and job-role recommendations.")

    if not st.session_state.resumes:
        st.warning("Load resumes first.")
        return

    candidate_names = [resume["name"] for resume in st.session_state.resumes]
    selected_name = st.selectbox("Candidate", candidate_names)
    selected_resume = next(resume for resume in st.session_state.resumes if resume["name"] == selected_name)

    recommendation = candidate_recommendation(selected_name, selected_resume["text"], st.session_state.job_text)
    strength = recommendation["strength"]
    match = recommendation["match"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Match Score", match["match_score"])
    col2.metric("Resume Strength", strength["strength_score"])
    col3.metric("Decision", recommendation["decision"])

    st.subheader("Missing Skills")
    st.write(format_list(recommendation["missing_skills"], limit=25))

    st.subheader("Suggestions")
    for suggestion in recommendation["suggestions"]:
        st.write(f"- {suggestion}")

    st.subheader("Job Recommendations")
    jobs = load_sample_jobs()
    job_matches = recommend_jobs_for_resume(selected_resume["text"], jobs)
    if not job_matches.empty:
        st.dataframe(
            job_matches[["job_title", "company", "match_score", "skill_match_percentage", "recommendation"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No sample job descriptions available.")


def results_page() -> None:
    display_page_title("Results Page", "Final screening output for recruiter-side shortlisting and reporting.")

    ranking = get_ranking()
    if ranking.empty:
        st.warning("Run screening to generate final results.")
        return

    pool = analyze_candidate_pool(st.session_state.resumes, st.session_state.job_text)
    top = ranking.iloc[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Candidates", pool["total_candidates"])
    col2.metric("Shortlisted", pool["shortlisted_candidates"])
    col3.metric("Best Match", top["candidate_name"])

    st.subheader("Final Shortlist")
    shortlist = ranking[ranking["match_score"] >= 50]
    st.dataframe(
        shortlist[["rank", "candidate_name", "match_score", "recommendation"]],
        use_container_width=True,
        hide_index=True,
    )

    report = StringIO()
    report.write("# AI Resume Screening Report\n\n")
    report.write(f"Total candidates: {pool['total_candidates']}\n")
    report.write(f"Shortlisted candidates: {pool['shortlisted_candidates']}\n")
    report.write(f"Top candidate: {top['candidate_name']} ({top['match_score']})\n\n")
    report.write("## Required Skills\n")
    report.write(", ".join(pool["job_analysis"]["required_skills"]) + "\n\n")
    report.write("## Ranking\n")
    for _, row in ranking.iterrows():
        report.write(f"{row['rank']}. {row['candidate_name']} - {row['match_score']} - {row['recommendation']}\n")

    st.download_button(
        "Download Screening Report",
        report.getvalue(),
        file_name="screening_report.md",
        mime="text/markdown",
        use_container_width=True,
    )


def main() -> None:
    initialize_state()
    page = sidebar()
    pages = {
        "Home": home_page,
        "Resume Upload": resume_upload_page,
        "Job Description Upload": job_description_page,
        "Candidate Ranking": candidate_ranking_page,
        "Analytics Dashboard": analytics_dashboard_page,
        "Recommendations": recommendations_page,
        "Results Page": results_page,
    }
    pages[page]()


if __name__ == "__main__":
    main()
