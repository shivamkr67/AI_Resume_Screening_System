"""Train candidate suitability classifiers.

The model uses engineered NLP matching features so it remains interpretable for
placement interviews and recruiter demos.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .matching import calculate_tfidf_similarity
    from .preprocessing import (
        extract_education_requirements,
        extract_experience_keywords,
        extract_keywords,
        extract_skills,
    )
except ImportError:  # pragma: no cover
    from matching import calculate_tfidf_similarity  # type: ignore
    from preprocessing import (  # type: ignore
        extract_education_requirements,
        extract_experience_keywords,
        extract_keywords,
        extract_skills,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_training_data.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = DEFAULT_MODEL_DIR / "suitability_model.joblib"

FEATURE_COLUMNS = [
    "text_similarity",
    "skill_match_percentage",
    "keyword_match_percentage",
    "missing_skill_count",
    "matched_skill_count",
    "resume_skill_count",
    "required_skill_count",
    "experience_keyword_count",
    "education_keyword_count",
    "resume_word_count",
    "job_word_count",
]


def build_feature_row(resume_text: str, job_description: str) -> dict[str, float]:
    """Build one feature row for the classifier."""

    resume_skills = set(extract_skills(resume_text))
    job_skills = set(extract_skills(job_description))
    matched_skills = resume_skills & job_skills
    missing_skills = job_skills - resume_skills

    resume_keywords = set(extract_keywords(resume_text, top_n=40))
    job_keywords = set(extract_keywords(job_description, top_n=40))
    matched_keywords = resume_keywords & job_keywords

    skill_match = (len(matched_skills) / len(job_skills) * 100) if job_skills else 0.0
    keyword_match = (len(matched_keywords) / len(job_keywords) * 100) if job_keywords else 0.0

    return {
        "text_similarity": calculate_tfidf_similarity(resume_text, job_description) * 100,
        "skill_match_percentage": skill_match,
        "keyword_match_percentage": keyword_match,
        "missing_skill_count": float(len(missing_skills)),
        "matched_skill_count": float(len(matched_skills)),
        "resume_skill_count": float(len(resume_skills)),
        "required_skill_count": float(len(job_skills)),
        "experience_keyword_count": float(len(extract_experience_keywords(resume_text))),
        "education_keyword_count": float(len(extract_education_requirements(resume_text))),
        "resume_word_count": float(len(resume_text.split())),
        "job_word_count": float(len(job_description.split())),
    }


def build_feature_frame(records: Iterable[dict[str, str]]) -> pd.DataFrame:
    rows = [
        build_feature_row(record.get("resume_text", ""), record.get("job_description", ""))
        for record in records
    ]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS).fillna(0)


def _load_training_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    data = pd.read_csv(path)
    required_columns = {"resume_text", "job_description", "label"}
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"Training data is missing columns: {sorted(missing)}")
    return data


def _candidate_models() -> dict[str, object]:
    models: dict[str, object] = {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=7,
            min_samples_leaf=2,
            random_state=42,
            class_weight="balanced",
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )
    except Exception:
        pass

    return models


def _evaluate_model(model, x_test, y_test) -> dict[str, float]:
    predictions = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }

    if hasattr(model, "predict_proba") and len(set(y_test)) == 2:
        probabilities = model.predict_proba(x_test)[:, 1]
        metrics["roc_auc"] = roc_auc_score(y_test, probabilities)
    else:
        metrics["roc_auc"] = 0.0
    return metrics


def train_models(
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> tuple[object, pd.DataFrame]:
    """Train all available classifiers and save the best model bundle."""

    data = _load_training_data(data_path)
    x = build_feature_frame(data.to_dict(orient="records"))
    y = data["label"].astype(int)

    stratify = y if y.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=42,
        stratify=stratify,
    )

    results: list[dict[str, object]] = []
    trained_models: dict[str, object] = {}
    for name, model in _candidate_models().items():
        model.fit(x_train, y_train)
        metrics = _evaluate_model(model, x_test, y_test)
        trained_models[name] = model
        results.append({"model": name, **metrics})

    metrics_df = pd.DataFrame(results).sort_values(["f1", "accuracy"], ascending=False)
    best_name = str(metrics_df.iloc[0]["model"])
    best_model = trained_models[best_name]

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_model,
        "best_model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics_df.to_dict(orient="records"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, model_dir / "suitability_model.joblib")
    metrics_df.to_csv(model_dir / "model_metrics.csv", index=False)
    (model_dir / "model_metrics.json").write_text(json.dumps(bundle["metrics"], indent=2), encoding="utf-8")
    return best_model, metrics_df


def load_model(model_path: str | Path = MODEL_PATH) -> dict[str, object] | None:
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)


def predict_suitability(
    resume_text: str,
    job_description: str,
    model_path: str | Path = MODEL_PATH,
) -> dict[str, object]:
    """Predict Suitable Candidate vs Not Suitable Candidate."""

    bundle = load_model(model_path)
    if not bundle:
        return {
            "prediction": "Model Not Trained",
            "probability": 0.0,
            "model": "Unavailable",
        }

    features = pd.DataFrame([build_feature_row(resume_text, job_description)], columns=bundle["feature_columns"])
    model = bundle["model"]
    prediction = int(model.predict(features)[0])
    probability = 0.0
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(features)[0][1])

    return {
        "prediction": "Suitable Candidate" if prediction == 1 else "Not Suitable Candidate",
        "probability": round(probability * 100, 2),
        "model": bundle.get("best_model_name", "Saved Model"),
    }


def main() -> None:
    _, metrics = train_models()
    print(metrics.to_string(index=False))
    print(f"Saved model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
