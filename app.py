import re
from pathlib import Path

import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Movie Review Sentiment", page_icon="🎬")

MODEL_PATH = Path(__file__).parent / "model_prod.pkl"

st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(135deg, #667eea, #764ba2, #f093fb, #4facfe);
    background-size: 300% 300%;
    animation: bg 15s ease infinite;
}
@keyframes bg {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
header, footer, #MainMenu { visibility: hidden; }
.block-container {
    background: rgba(150, 100, 0, 0.92);
    border-radius: 20px;
    padding: 2rem 2.5rem !important;
    margin-top: 3rem;
    max-width: 700px;
    box-shadow: 0 10px 30px rgba(0, 255, 255, 0.2);
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_resources():
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)
    bundle = joblib.load(MODEL_PATH)
    return bundle["Model"], bundle["BOW"], set(stopwords.words("english")), WordNetLemmatizer()


def preprocess_text(text, stop_words, lemmatizer):
    text = re.sub(r"[^a-zA-Z\s]", "", text.lower())
    return " ".join(lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words)


model, bow, stop_words, lemmatizer = load_resources()

st.title("🎬 Movie Review Sentiment Analysis")
st.write("Paste a movie review and the model will predict whether it is positive or negative.")

review = st.text_area("Your review", height=200, placeholder="This movie was absolutely fantastic...")

if st.button("Analyze", type="primary"):
    cleaned = preprocess_text(review, stop_words, lemmatizer)
    if not cleaned:
        st.warning("Please enter a review first.")
    else:
        features = bow.transform([cleaned])
        label = model.predict(features)[0]
        probs = dict(zip(model.classes_, model.predict_proba(features)[0]))

        if label == "positive":
            st.success(f"😊 Positive ({probs[label]:.1%} confidence)")
        else:
            st.error(f"😞 Negative ({probs[label]:.1%} confidence)")

        st.progress(float(probs["positive"]), text=f"Positive probability: {probs['positive']:.1%}")