import streamlit as st
import pdfplumber
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Resume Screener")

job = st.text_area("Paste the job description")
files = st.file_uploader("Upload resumes (PDF)", type=["pdf"],
                         accept_multiple_files=True)

def read_pdf(file):
    with pdfplumber.open(file) as pdf:
        return " ".join(page.extract_text() or "" for page in pdf.pages)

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