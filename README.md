# Resume Screener

A Streamlit app that ranks resumes against a job description and shows which required skills each candidate has or lacks.

## Features
- Upload multiple PDF resumes
- Match score using TF-IDF and cosine similarity
- Ranking table, best match first
- Skill-gap detection (has / missing)

## Screenshots
![Ranking](screenshots/ranking.png)
![Skill match](screenshots/skills.png)

## Tech Stack
Python, Streamlit, scikit-learn, pandas, pdfplumber

## How to Run
```
git clone https://github.com/Krish07-tech-prog/Resume-screener.git
cd Resume-screener
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## How It Works
1. Text is extracted from each PDF.
2. The job description and resumes are converted to TF-IDF vectors.
3. Cosine similarity gives the match score.
4. A keyword list checks which skills are present.

## Future Improvements
- ML model to classify resume categories
- Support for Word (.docx) resumes
- Semantic matching with sentence-transformers