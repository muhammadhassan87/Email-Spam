import re
import string
from pathlib import Path

import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import pickle

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Email Spam Detection System", page_icon="📧", layout="centered")

# ------------------ NLTK SETUP ------------------
# Streamlit Cloud has a fresh environment, so required NLTK data must be downloaded there.
@st.cache_resource(show_spinner=False)
def setup_nltk():
    resources = [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ]
    for package, resource in resources:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)
    return set(stopwords.words("english")), PorterStemmer()

STOP_WORDS, stemmer = setup_nltk()

# ------------------ LOAD MODEL FILES ------------------
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource(show_spinner=False)
def load_model_files():
    with open(BASE_DIR / "tfidf.pkl", "rb") as f:
        tfidf_vectorizer = pickle.load(f)
    with open(BASE_DIR / "model.pkl", "rb") as f:
        classifier_model = pickle.load(f)
    return tfidf_vectorizer, classifier_model

tfidf, model = load_model_files()

# ------------------ TEXT PREPROCESSING ------------------
def transform_text(text: str) -> str:
    text = text.lower()
    tokens = nltk.word_tokenize(text)

    cleaned_words = []
    for word in tokens:
        if re.fullmatch(r"[a-z0-9]+", word):
            if word not in STOP_WORDS and word not in string.punctuation:
                cleaned_words.append(stemmer.stem(word))

    return " ".join(cleaned_words)

# ------------------ UI ------------------
st.title("📧 Email Spam Detection System")
st.write("Paste an email message below and the model will classify it as **Spam** or **Not Spam**.")

message = st.text_area(
    "Enter email message",
    height=220,
    placeholder="Example: Congratulations! You won a free prize. Click here now...",
)

if st.button("Check Email"):
    if not message.strip():
        st.warning("Please enter an email message first.")
    else:
        processed_text = transform_text(message)
        vector_input = tfidf.transform([processed_text])
        prediction = model.predict(vector_input)[0]

        if prediction == 1:
            st.error("🚨 Spam Email Detected")
        else:
            st.success("✅ Not Spam / Safe Email")

st.caption("Made by Muhammad Anas Rathore")
