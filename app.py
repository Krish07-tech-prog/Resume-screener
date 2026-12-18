import streamlit as st
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Resume Screener")

job = st.text_area("Paste the job description")
file = st.file_uploader("Upload a resume (PDF)", type=["pdf"])

if file and job.strip():
    with pdfplumber.open(file) as pdf:
        text = " ".join(page.extract_text() or "" for page in pdf.pages)

    if text.strip():
        vectors = TfidfVectorizer(stop_words="english").fit_transform([job, text])
        score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        st.metric("Match score", f"{score:.0%}")
        with st.expander("Extracted resume text"):
            st.write(text)
    else:
        st.warning("No text found. Upload a text-based PDF, not a scanned image.")