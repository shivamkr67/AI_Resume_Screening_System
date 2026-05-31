"""NLP preprocessing, skill extraction, and job description analysis."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Iterable


FALLBACK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "this",
    "to",
    "with",
    "you",
    "your",
}


SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("python",),
    "Java": ("java",),
    "JavaScript": ("javascript", "java script", "js"),
    "TypeScript": ("typescript", "ts"),
    "C++": ("c++", "cpp"),
    "C": (" c ", "c programming"),
    "C#": ("c#", "c sharp"),
    "SQL": ("sql", "mysql", "postgresql", "postgres", "sqlite"),
    "NoSQL": ("nosql", "mongodb", "dynamodb", "cassandra"),
    "HTML": ("html", "html5"),
    "CSS": ("css", "css3"),
    "React": ("react", "react.js", "reactjs"),
    "Angular": ("angular",),
    "Vue": ("vue", "vue.js"),
    "Node.js": ("node.js", "nodejs", "node js"),
    "Express.js": ("express.js", "expressjs", "express js"),
    "Django": ("django",),
    "Flask": ("flask",),
    "FastAPI": ("fastapi", "fast api"),
    "Spring Boot": ("spring boot",),
    "REST API": ("rest api", "restful", "api development"),
    "GraphQL": ("graphql",),
    "Git": ("git", "github", "gitlab", "bitbucket"),
    "Docker": ("docker", "containerization", "containers"),
    "Kubernetes": ("kubernetes", "k8s"),
    "Linux": ("linux", "unix"),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure", "microsoft azure"),
    "GCP": ("gcp", "google cloud"),
    "CI/CD": ("ci/cd", "ci cd", "github actions", "jenkins"),
    "Terraform": ("terraform",),
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning", "neural networks", "neural network"),
    "NLP": ("nlp", "natural language processing"),
    "Computer Vision": ("computer vision", "opencv"),
    "Data Science": ("data science", "data scientist"),
    "Pandas": ("pandas",),
    "NumPy": ("numpy",),
    "Scikit-learn": ("scikit-learn", "sklearn", "scikit learn"),
    "TensorFlow": ("tensorflow", "tf"),
    "PyTorch": ("pytorch", "torch"),
    "Keras": ("keras",),
    "XGBoost": ("xgboost", "xgb"),
    "Matplotlib": ("matplotlib",),
    "Seaborn": ("seaborn",),
    "Plotly": ("plotly",),
    "Power BI": ("power bi", "powerbi"),
    "Tableau": ("tableau",),
    "Excel": ("excel", "advanced excel"),
    "Statistics": ("statistics", "statistical analysis"),
    "A/B Testing": ("a/b testing", "ab testing"),
    "Feature Engineering": ("feature engineering",),
    "Model Deployment": ("model deployment", "ml deployment", "model serving"),
    "MLOps": ("mlops", "ml ops"),
    "Streamlit": ("streamlit",),
    "LangChain": ("langchain",),
    "LLMs": ("llm", "llms", "large language models"),
    "RAG": ("rag", "retrieval augmented generation"),
    "Spark": ("spark", "apache spark", "pyspark"),
    "Hadoop": ("hadoop",),
    "Airflow": ("airflow", "apache airflow"),
    "Kafka": ("kafka", "apache kafka"),
    "ETL": ("etl", "data pipeline", "data pipelines"),
    "Data Warehousing": ("data warehouse", "data warehousing", "snowflake", "redshift", "bigquery"),
    "OOP": ("oop", "object oriented programming"),
    "DSA": ("dsa", "data structures", "algorithms"),
    "System Design": ("system design", "scalability", "distributed systems"),
    "Microservices": ("microservices", "microservice"),
    "Agile": ("agile", "scrum", "kanban"),
    "Testing": ("testing", "unit testing", "pytest", "junit", "selenium"),
}


SKILL_CATEGORIES: dict[str, str] = {
    "Python": "Programming",
    "Java": "Programming",
    "JavaScript": "Programming",
    "TypeScript": "Programming",
    "C++": "Programming",
    "C": "Programming",
    "C#": "Programming",
    "SQL": "Databases",
    "NoSQL": "Databases",
    "HTML": "Frontend",
    "CSS": "Frontend",
    "React": "Frontend",
    "Angular": "Frontend",
    "Vue": "Frontend",
    "Node.js": "Backend",
    "Express.js": "Backend",
    "Django": "Backend",
    "Flask": "Backend",
    "FastAPI": "Backend",
    "Spring Boot": "Backend",
    "REST API": "Backend",
    "GraphQL": "Backend",
    "Git": "Tools",
    "Docker": "DevOps",
    "Kubernetes": "DevOps",
    "Linux": "Tools",
    "AWS": "Cloud",
    "Azure": "Cloud",
    "GCP": "Cloud",
    "CI/CD": "DevOps",
    "Terraform": "DevOps",
    "Machine Learning": "AI/ML",
    "Deep Learning": "AI/ML",
    "NLP": "AI/ML",
    "Computer Vision": "AI/ML",
    "Data Science": "AI/ML",
    "Pandas": "Data",
    "NumPy": "Data",
    "Scikit-learn": "AI/ML",
    "TensorFlow": "AI/ML",
    "PyTorch": "AI/ML",
    "Keras": "AI/ML",
    "XGBoost": "AI/ML",
    "Matplotlib": "Visualization",
    "Seaborn": "Visualization",
    "Plotly": "Visualization",
    "Power BI": "Visualization",
    "Tableau": "Visualization",
    "Excel": "Data",
    "Statistics": "Data",
    "A/B Testing": "Data",
    "Feature Engineering": "AI/ML",
    "Model Deployment": "MLOps",
    "MLOps": "MLOps",
    "Streamlit": "Deployment",
    "LangChain": "AI/ML",
    "LLMs": "AI/ML",
    "RAG": "AI/ML",
    "Spark": "Data Engineering",
    "Hadoop": "Data Engineering",
    "Airflow": "Data Engineering",
    "Kafka": "Data Engineering",
    "ETL": "Data Engineering",
    "Data Warehousing": "Data Engineering",
    "OOP": "CS Fundamentals",
    "DSA": "CS Fundamentals",
    "System Design": "CS Fundamentals",
    "Microservices": "Backend",
    "Agile": "Process",
    "Testing": "Quality",
}


EDUCATION_PATTERNS = (
    r"\bbachelor(?:'s)?\b",
    r"\bmaster(?:'s)?\b",
    r"\bph\.?d\.?\b",
    r"\bb\.?tech\b",
    r"\bm\.?tech\b",
    r"\bb\.?e\.?\b",
    r"\bm\.?s\.?\b",
    r"\bb\.?s\.?\b",
    r"\bcomputer science\b",
    r"\binformation technology\b",
    r"\bengineering\b",
)


EXPERIENCE_PATTERNS = (
    r"\b\d+\+?\s*(?:years?|yrs?)\b",
    r"\b(?:fresher|intern|internship|entry level|junior|mid level|senior)\b",
    r"\b(?:experience|professional experience|hands-on|production)\b",
)


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    """Return NLTK stopwords when installed, otherwise a compact fallback set."""

    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        return FALLBACK_STOPWORDS


@lru_cache(maxsize=1)
def get_lemmatizer():
    """Return a WordNet lemmatizer if NLTK data is available."""

    try:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("testing")
        return lemmatizer
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_spacy_model():
    """Load spaCy if available; fall back to a blank English pipeline."""

    try:
        import spacy

        try:
            return spacy.load("en_core_web_sm")
        except Exception:
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp
    except Exception:
        return None


def clean_text(text: str) -> str:
    """Normalize whitespace and remove resume parsing artifacts."""

    if not text:
        return ""
    text = re.sub(r"\S+@\S+", " email ", text)
    text = re.sub(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b", " phone ", text)
    text = text.replace("\u2022", " ")
    text = re.sub(r"[_|]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_for_matching(text: str) -> str:
    """Lowercase text with padding to simplify alias lookup."""

    cleaned = clean_text(text).lower()
    cleaned = re.sub(r"[^a-z0-9+#./\-\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return f" {cleaned} "


def tokenize_text(text: str) -> list[str]:
    """Tokenize with spaCy when possible, otherwise use a regex tokenizer."""

    nlp = get_spacy_model()
    if nlp is not None:
        return [
            token.text.lower()
            for token in nlp(clean_text(text))
            if not token.is_space and not token.is_punct
        ]
    return re.findall(r"[a-zA-Z][a-zA-Z+#.-]{1,}", clean_text(text).lower())


def remove_stopwords(tokens: Iterable[str]) -> list[str]:
    stopwords = get_stopwords()
    return [token for token in tokens if token.lower() not in stopwords and len(token) > 1]


def lemmatize_tokens(tokens: Iterable[str]) -> list[str]:
    lemmatizer = get_lemmatizer()
    if lemmatizer is None:
        return list(tokens)
    return [lemmatizer.lemmatize(token) for token in tokens]


def preprocess_text(text: str) -> str:
    """Clean, tokenize, remove stopwords, and lemmatize text."""

    tokens = tokenize_text(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)


def _contains_alias(normalized_text: str, alias: str) -> bool:
    alias = alias.strip().lower()
    if not alias:
        return False
    if alias.startswith(" ") or alias.endswith(" "):
        return alias in normalized_text

    escaped = re.escape(alias)
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", normalized_text) is not None


def extract_skills(text: str) -> list[str]:
    """Extract canonical skill names from free text using an alias dictionary."""

    normalized_text = normalize_for_matching(text)
    skills = [
        skill
        for skill, aliases in SKILL_ALIASES.items()
        if any(_contains_alias(normalized_text, alias) for alias in aliases)
    ]
    return sorted(set(skills))


def categorize_skills(skills: Iterable[str]) -> dict[str, list[str]]:
    """Group extracted skills by recruiter-friendly categories."""

    grouped: dict[str, list[str]] = {}
    for skill in skills:
        category = SKILL_CATEGORIES.get(skill, "Other")
        grouped.setdefault(category, []).append(skill)
    return {category: sorted(values) for category, values in sorted(grouped.items())}


def extract_keywords(text: str, top_n: int = 20, min_length: int = 3) -> list[str]:
    """Extract important keywords using lemmatized term frequency."""

    processed = preprocess_text(text)
    tokens = [
        token
        for token in processed.split()
        if len(token) >= min_length and not token.isdigit()
    ]
    counts = Counter(tokens)
    return [word for word, _ in counts.most_common(top_n)]


def extract_experience_keywords(text: str) -> list[str]:
    normalized = normalize_for_matching(text)
    matches: list[str] = []
    for pattern in EXPERIENCE_PATTERNS:
        matches.extend(match.group(0).strip() for match in re.finditer(pattern, normalized))
    return sorted(set(matches))


def extract_years_of_experience(text: str) -> int:
    """Return the largest explicit years-of-experience mention."""

    years = [
        int(match.group(1))
        for match in re.finditer(r"\b(\d+)\+?\s*(?:years?|yrs?)\b", text.lower())
    ]
    return max(years) if years else 0


def extract_education_requirements(text: str) -> list[str]:
    normalized = normalize_for_matching(text)
    matches: list[str] = []
    for pattern in EDUCATION_PATTERNS:
        matches.extend(match.group(0).strip() for match in re.finditer(pattern, normalized))
    return sorted(set(matches))


def analyze_job_description(text: str) -> dict[str, object]:
    """Extract skills, technologies, experience, education, and keywords from a JD."""

    skills = extract_skills(text)
    return {
        "required_skills": skills,
        "technologies": categorize_skills(skills),
        "experience_keywords": extract_experience_keywords(text),
        "education_requirements": extract_education_requirements(text),
        "keywords": extract_keywords(text, top_n=30),
        "clean_text": clean_text(text),
    }


def build_skill_dictionary_rows() -> list[dict[str, str]]:
    """Return skill dictionary rows for export/documentation."""

    rows: list[dict[str, str]] = []
    for skill, aliases in SKILL_ALIASES.items():
        rows.append(
            {
                "skill": skill,
                "category": SKILL_CATEGORIES.get(skill, "Other"),
                "aliases": "; ".join(aliases),
            }
        )
    return rows
