"""Visualization helpers for Streamlit and report generation."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    import plotly.express as px
except Exception:  # pragma: no cover - plotly is optional at runtime
    px = None


COLOR_SEQUENCE = ["#1f7a8c", "#f4a261", "#7a4e9d", "#2a9d8f", "#e76f51", "#4c78a8"]


def _empty_matplotlib(title: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_title(title)
    ax.text(0.5, 0.5, "No data available", ha="center", va="center")
    ax.axis("off")
    return fig


def candidate_ranking_chart(ranking: pd.DataFrame):
    if ranking.empty:
        return _empty_matplotlib("Candidate Ranking")

    chart_df = ranking.sort_values("match_score", ascending=True)
    if px:
        return px.bar(
            chart_df,
            x="match_score",
            y="candidate_name",
            orientation="h",
            color="recommendation",
            color_discrete_sequence=COLOR_SEQUENCE,
            title="Candidate Ranking by Match Score",
            labels={"match_score": "Match Score", "candidate_name": "Candidate"},
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=chart_df, x="match_score", y="candidate_name", ax=ax, color=COLOR_SEQUENCE[0])
    ax.set_title("Candidate Ranking by Match Score")
    ax.set_xlabel("Match Score")
    ax.set_ylabel("Candidate")
    return fig


def match_score_comparison_chart(ranking: pd.DataFrame):
    if ranking.empty:
        return _empty_matplotlib("Match Score Comparison")

    columns = ["text_similarity", "skill_match_percentage", "keyword_match_percentage"]
    comparison = ranking[["candidate_name", *columns]].melt(
        id_vars="candidate_name",
        var_name="metric",
        value_name="score",
    )
    comparison["metric"] = comparison["metric"].str.replace("_", " ").str.title()

    if px:
        return px.bar(
            comparison,
            x="candidate_name",
            y="score",
            color="metric",
            barmode="group",
            color_discrete_sequence=COLOR_SEQUENCE,
            title="Text, Skill, and Keyword Match Comparison",
            labels={"candidate_name": "Candidate", "score": "Score"},
        )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=comparison, x="candidate_name", y="score", hue="metric", ax=ax)
    ax.set_title("Text, Skill, and Keyword Match Comparison")
    ax.tick_params(axis="x", rotation=25)
    return fig


def skill_distribution_chart(skill_lists: Iterable[Iterable[str]]):
    counter: Counter[str] = Counter()
    for skills in skill_lists:
        counter.update(skills)

    if not counter:
        return _empty_matplotlib("Skill Distribution")

    df = pd.DataFrame(counter.most_common(15), columns=["skill", "count"])
    if px:
        return px.bar(
            df,
            x="count",
            y="skill",
            orientation="h",
            color="count",
            color_continuous_scale=["#edf6f9", "#1f7a8c"],
            title="Skill Distribution Across Candidates",
            labels={"count": "Frequency", "skill": "Skill"},
        )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x="count", y="skill", ax=ax, color=COLOR_SEQUENCE[3])
    ax.set_title("Skill Distribution Across Candidates")
    return fig


def top_skills_chart(skills: Iterable[str], title: str = "Top Required Skills"):
    counter = Counter(skills)
    if not counter:
        return _empty_matplotlib(title)

    df = pd.DataFrame(counter.most_common(12), columns=["skill", "count"])
    if px:
        return px.pie(
            df,
            names="skill",
            values="count",
            hole=0.42,
            color_discrete_sequence=COLOR_SEQUENCE,
            title=title,
        )

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(df["count"], labels=df["skill"], autopct="%1.0f%%")
    ax.set_title(title)
    return fig


def model_performance_chart(metrics: pd.DataFrame):
    if metrics.empty:
        return _empty_matplotlib("Model Performance")

    plot_df = metrics.melt(id_vars="model", var_name="metric", value_name="score")
    plot_df = plot_df[plot_df["metric"].isin(["accuracy", "precision", "recall", "f1"])]

    if px:
        return px.bar(
            plot_df,
            x="model",
            y="score",
            color="metric",
            barmode="group",
            color_discrete_sequence=COLOR_SEQUENCE,
            title="ML Model Performance Comparison",
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=plot_df, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("ML Model Performance Comparison")
    return fig


def render_chart_to_file(fig, path: str) -> None:
    """Save a Plotly or Matplotlib figure to disk when supported."""

    if hasattr(fig, "write_image"):
        try:
            fig.write_image(path)
            return
        except Exception:
            pass
    fig.savefig(path, bbox_inches="tight", dpi=160)
