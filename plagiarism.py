
import re
from pathlib import Path

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Clean document text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Read TXT and PDF documents
def read_document(file_path):

    file_path = Path(file_path)

    if file_path.suffix.lower() == ".txt":

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

    elif file_path.suffix.lower() == ".pdf":

        reader = PdfReader(file_path)

        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

    else:
        raise ValueError("Unsupported file format")

    return text


# Project folder
base_folder = Path(__file__).parent
dataset_folder = base_folder / "dataset"

# Read original document
original_path = dataset_folder / "original.txt"

original_text = read_document(original_path)

# Read reference documents
reference_paths = [
    dataset_folder / "reference1.txt",
    dataset_folder / "reference2.txt"
]

reference_texts = [
    read_document(path) for path in reference_paths
]

# Clean documents
original_text = clean_text(original_text)

reference_texts = [
    clean_text(text) for text in reference_texts
]

# Combine documents
documents = [original_text] + reference_texts

# TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# Calculate similarity
scores = cosine_similarity(
    tfidf_matrix[0:1],
    tfidf_matrix[1:]
)

# Display result
print("\nPLAGIARISM DETECTION REPORT")

for i, score in enumerate(scores[0]):

    percentage = score * 100

    print(
        f"Reference Document {i + 1}: "
        f"{percentage:.2f}% similarity"
    )

# Find the most similar reference document
best_match_index = scores[0].argmax()

# Get the highest similarity score
highest_score = scores[0][best_match_index] * 100

# Display the best match
print("\nMOST SIMILAR DOCUMENT")
print("Document:", best_match_index + 1)
print("Similarity:", round(highest_score, 2), "%")

 