# AI Resume Screening & Job Matching System

Production-ready NLP application for resume parsing, job description analysis, candidate ranking, skill-gap detection, and ML-based suitability prediction.

This project is built for Software Engineer, AI/ML Engineer, Data Science Intern, and product-based company placement portfolios.

## Project Overview

Recruiters often screen hundreds of resumes manually. This system automates the first screening pass by extracting text from resumes, analyzing the job description, identifying skills and keywords, calculating candidate-job match scores, and recommending the most suitable candidates.

The application combines:

- PDF, DOCX, and TXT parsing
- NLP preprocessing with NLTK and spaCy-compatible fallbacks
- Skill and keyword extraction
- TF-IDF vectorization
- Cosine similarity scoring
- ML classification for Suitable Candidate vs Not Suitable Candidate
- Streamlit dashboard for recruiter-side shortlisting

## Architecture Diagram

```mermaid
flowchart LR
    A["PDF/DOCX/TXT Resumes"] --> B["Parser Layer"]
    C["Job Description Text/File"] --> B
    B --> D["NLP Preprocessing"]
    D --> E["Skill and Keyword Extraction"]
    D --> F["TF-IDF Vectorization"]
    F --> G["Cosine Similarity"]
    E --> H["Skill and Keyword Match"]
    G --> I["Ranking Engine"]
    H --> I
    I --> J["Recommendation System"]
    I --> K["ML Suitability Classifier"]
    J --> L["Streamlit Dashboard"]
    K --> L
    L --> M["Reports and Deployment"]
```

## Features

- Upload multiple resumes in PDF, DOCX, or TXT format
- Upload or paste job descriptions
- Extract required skills, technologies, experience keywords, and education requirements
- Clean text, tokenize, remove stopwords, and lemmatize content
- Extract resume skills and job keywords
- Rank candidates using TF-IDF and cosine similarity
- Calculate resume match score, skill match percentage, and keyword match percentage
- Detect missing skills such as Docker, SQL, Machine Learning, and MLOps
- Generate recruiter-friendly candidate recommendations
- Recommend matching jobs for a candidate profile
- Train Logistic Regression, Random Forest, and optional XGBoost classifiers
- Compare ML model performance
- Display dashboards with Matplotlib, Seaborn, and Plotly-compatible charts
- Export rankings and screening reports

## Technologies Used

- Python
- Streamlit
- NLTK
- spaCy
- PyPDF2
- pdfplumber
- python-docx
- scikit-learn
- Logistic Regression
- Random Forest
- XGBoost
- TF-IDF Vectorizer
- Cosine Similarity
- Pandas and NumPy
- Matplotlib, Seaborn, and Plotly
- Joblib model persistence

## Project Structure

```text
AI_Resume_Screening_System/
|-- app.py
|-- requirements.txt
|-- runtime.txt
|-- README.md
|-- models/
|   |-- .gitkeep
|-- data/
|   |-- sample_job_descriptions.csv
|   |-- sample_training_data.csv
|-- resumes/
|   |-- sample_ai_ml_resume.txt
|   |-- sample_backend_resume.txt
|   |-- sample_data_analyst_resume.txt
|   |-- sample_full_stack_resume.txt
|   |-- sample_low_match_resume.txt
|-- job_descriptions/
|   |-- ai_ml_engineer_jd.txt
|   |-- data_science_intern_jd.txt
|   |-- software_engineer_jd.txt
|-- src/
|   |-- parser.py
|   |-- preprocessing.py
|   |-- matching.py
|   |-- recommendation.py
|   |-- train.py
|   |-- visualization.py
|-- assets/
|   |-- architecture.mmd
|-- reports/
|   |-- .gitkeep
```

## Installation

```bash
git clone https://github.com/<your-username>/AI_Resume_Screening_System.git
cd AI_Resume_Screening_System

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The app also works without `en_core_web_sm` because it falls back to a blank spaCy pipeline and regex tokenization.

## Run Locally

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

## Train ML Models

```bash
python src/train.py
```

The training script compares available models and saves:

- `models/suitability_model.joblib`
- `models/model_metrics.csv`
- `models/model_metrics.json`

The Streamlit app loads the saved model automatically. If no saved model exists, it still runs ranking and recommendations using the NLP matching engine.

## Deployment

### Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to Streamlit Community Cloud.
3. Select the GitHub repository.
4. Set the main file path to `app.py`.
5. Keep `runtime.txt` so the deployment uses Python 3.11.
6. Deploy.

### Manual Server Deployment

```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

## Screenshots

Home dashboard:

![Home dashboard](reports/screenshots/home.png)

## Resume Alignment

This project fully supports these resume bullets:

- Built an NLP-based resume screening and candidate-job matching system.
- Implemented TF-IDF vectorization and Cosine Similarity for resume ranking.
- Created skill extraction and keyword analysis from resumes and job descriptions.
- Designed an AI pipeline for automated recruiter-side shortlisting.
- Developed an interactive Streamlit application and deployed it publicly.

## Future Improvements

- Add transformer embeddings with Sentence-BERT
- Add OCR for scanned PDF resumes
- Add recruiter feedback loop for continuous model retraining
- Add authentication and database-backed candidate history
- Add email shortlisting workflow
- Add LLM-generated interview questions from missing skills

## Disclaimer

This project is for portfolio, education, and recruiter productivity demonstrations. Final hiring decisions should include human review and fair evaluation practices.
