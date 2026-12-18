import streamlit as st
import pdfplumber
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = ["python", "pandas", "numpy", "sql", "machine learning",
          "power bi", "excel", "tableau", "statistics", "deep learning",
          "matplotlib", "seaborn", "tensorflow", "git"]


def find_skills(text):
    text = text.lower()
    return [s for s in SKILLS if s in text]


def read_pdf(file):
    with pdfplumber.open(file) as pdf:
        return " ".join(page.extract_text() or "" for page in pdf.pages)


st.title("Resume Screener")

job = st.text_area("Paste the job description")
files = st.file_uploader("Upload resumes (PDF)", type=["pdf"],
                         accept_multiple_files=True)

if files and job.strip():
    names, texts = [], []
    for f in files:
        text = read_pdf(f)
        if text.strip():
            names.append(f.name)
            texts.append(text)
        else:
            st.warning(f"No text found in {f.name} (scanned image?)")

    if texts:
        vectors = TfidfVectorizer(stop_words="english").fit_transform([job] + texts)
        scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

        df = pd.DataFrame({"Resume": names, "Match score": scores})
        df = df.sort_values("Match score", ascending=False).reset_index(drop=True)
        df.index += 1
        df["Match score"] = (df["Match score"] * 100).round(1).astype(str) + "%"

        st.subheader("Ranking")
        st.table(df)

        required = find_skills(job)
        st.subheader("Skill match")
        for name, text in zip(names, texts):
            have = find_skills(text)
            matched = [s for s in required if s in have]
            missing = [s for s in required if s not in have]
            st.write(f"**{name}**")
            st.write("✅ Has: " + (", ".join(matched) or "none"))
            st.write("❌ Missing: " + (", ".join(missing) or "none"))