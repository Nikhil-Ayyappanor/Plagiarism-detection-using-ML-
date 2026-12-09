
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Plagiarism Detection System")

st.header("Upload Documents")

original_file = st.file_uploader(
    "Upload Original Document",
    type=["txt", "pdf"]
)

reference_files = st.file_uploader(
    "Upload Reference Documents",
    type=["txt", "pdf"],
    accept_multiple_files=True
)

def extract_text(file):
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        return text

    else:
        return file.getvalue().decode("utf-8", errors="ignore")


if st.button("Check Plagiarism"):

    if original_file and reference_files:

        original_text = extract_text(original_file)

        reference_texts = [
            extract_text(file) for file in reference_files
        ]

        documents = [original_text] + reference_texts

        vectorizer = TfidfVectorizer()

        tfidf_matrix = vectorizer.fit_transform(documents)

        scores = cosine_similarity(
            tfidf_matrix[0:1],
            tfidf_matrix[1:]
        ).flatten()

        st.subheader("Plagiarism Detection Results")

        for i, score in enumerate(scores):
            st.write(
                f"Reference Document {i+1}: "
                f"{score * 100:.2f}% similarity"
            )

        best_match = scores.argmax()

        st.success(
            f"Most similar document: Reference Document "
            f"{best_match + 1}"
        )

    else:
        st.warning("Please upload original and reference documents.")
