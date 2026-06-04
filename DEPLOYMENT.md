# Deployment Guide

## GitHub

```bash
git init
git add .
git commit -m "Build AI resume screening system"
git branch -M main
git remote add origin https://github.com/<your-username>/AI_Resume_Screening_System.git
git push -u origin main
```

## Streamlit Cloud

1. Open Streamlit Community Cloud.
2. Connect your GitHub account.
3. Select the repository.
4. Set main file path to `app.py`.
5. Confirm Python version from `runtime.txt`.
6. Deploy the app.

## Local Production Run

```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```
