import os
import re
import joblib
import pandas as pd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Page configuration (clean bright UI)
st.set_page_config(
    page_title="Product Review Sentiment Analyzer",
    page_icon="🛍️",
    layout="wide",
)

# Light, clean custom styling
st.markdown(
    """
    <style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    .result-card {
        padding: 1.25rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        background-color: #FFFFFF;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

for resource in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never", "neither", "but", "however"}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    return " ".join(
        lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in stop_words and len(tok) > 1
    )


@st.cache_resource
def load_artifact():
    model_path = "models/sentiment_pipeline.joblib"
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


artifact = load_artifact()

st.title("🛍️ Sentiment Analysis of Product Reviews")
st.caption("NLP-powered customer feedback classifier using TF-IDF & Machine Learning")

if artifact is None:
    st.error("Trained model not found! Please run `python train_and_eda.py` first to train and save the model.")
    st.stop()

st.sidebar.header("Model Info")
st.sidebar.success(f"**Active Model:** {artifact['model_name']}")
st.sidebar.markdown(
    """
    **Supported Classes:**
    - 🟢 **Positive** (4–5 Stars)
    - 🟡 **Neutral** (3 Stars)
    - 🔴 **Negative** (1–2 Stars)
    """
)

tab1, tab2 = st.tabs(["🔍 Single Review Analyzer", "📂 Batch CSV Analyzer"])

# --- TAB 1: SINGLE REVIEW ---
with tab1:
    st.subheader("Analyze a Customer Product Review")

    col_sample1, col_sample2, col_sample3 = st.columns(3)
    if col_sample1.button("Sample Positive Review"):
        st.session_state["review_input"] = (
            "Amazing sound quality and noise cancellation! Battery lasts two full days on a single charge."
        )
    if col_sample2.button("Sample Neutral Review"):
        st.session_state["review_input"] = (
            "The build quality is decent for the price, though the delivery took a bit longer than expected."
        )
    if col_sample3.button("Sample Negative Review"):
        st.session_state["review_input"] = (
            "Complete waste of money. Stopped charging after two days and customer support never responded."
        )

    review_text = st.text_area(
        "Enter or paste product review text:",
        value=st.session_state.get("review_input", ""),
        height=130,
        placeholder="e.g., Great battery life and sleek design, totally worth the price!",
    )

    if st.button("Analyze Sentiment", type="primary"):
        if not review_text.strip():
            st.warning("Please enter a product review before analyzing.")
        else:
            cleaned = clean_text(review_text)
            vec = artifact["vectorizer"].transform([cleaned])
            model = artifact["model"]
            prediction = model.predict(vec)[0]

            badge = {"Positive": "🟢 Positive", "Neutral": "🟡 Neutral", "Negative": "🔴 Negative"}.get(
                prediction, prediction
            )

            st.markdown(f"<div class='result-card'><h3>Predicted Sentiment: {badge}</h3></div>", unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vec)[0]
                prob_df = pd.DataFrame({
                    "Sentiment": model.classes_,
                    "Confidence (%)": (probs * 100).round(2),
                }).sort_values(by="Confidence (%)", ascending=False)

                st.write("#### Prediction Confidence Breakdown")
                st.bar_chart(prob_df.set_index("Sentiment"))
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

# --- TAB 2: BATCH CSV ---
with tab2:
    st.subheader("Upload a CSV File of Product Reviews")
    st.write("Upload any CSV file containing a `review_text` column to classify all reviews at once.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if "review_text" not in batch_df.columns:
            st.error("Your CSV must contain a column named `review_text`.")
        else:
            cleaned_series = batch_df["review_text"].fillna("").apply(clean_text)
            X_batch = artifact["vectorizer"].transform(cleaned_series)
            batch_df["Predicted_Sentiment"] = artifact["model"].predict(X_batch)

            st.success(f"Successfully analyzed {len(batch_df)} product reviews!")
            st.bar_chart(batch_df["Predicted_Sentiment"].value_counts())
            st.dataframe(batch_df[["review_text", "Predicted_Sentiment"]], use_container_width=True)

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_out,
                file_name="predicted_product_sentiments.csv",
                mime="text/csv",
            )