import re
import joblib
import numpy as np
from flask import Flask, render_template, request
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

app = Flask(__name__)

artifact = joblib.load("models/sentiment_pipeline.joblib")
model = artifact["model"]
vectorizer = artifact["vectorizer"]

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never", "neither", "but", "however"}

# Store recent predictions in memory for the live session feed
history_log = []


def clean_text(text):
    text = re.sub(r"http\S+|www\S+|<.*?>", " ", str(text).lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(
        lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words and len(w) > 1
    )


def get_keyword_drivers(cleaned_text):
    """Finds positive & negative trigger words in the review using model weights."""
    if not hasattr(model, "coef_"):
        return [], []
    feature_names = np.array(vectorizer.get_feature_names_out())
    classes = list(model.classes_)
    tokens = set(cleaned_text.split())
    pos_words, neg_words = [], []

    if "Positive" in classes and "Negative" in classes:
        pos_idx = classes.index("Positive")
        neg_idx = classes.index("Negative")
        for idx, feat in enumerate(feature_names):
            if feat in tokens:
                diff = model.coef_[pos_idx][idx] - model.coef_[neg_idx][idx]
                if diff > 0.15:
                    pos_words.append(feat)
                elif diff < -0.15:
                    neg_words.append(feat)
    return pos_words[:5], neg_words[:5]


@app.route("/", methods=["GET", "POST"])
def home():
    review = ""
    product = "Sony WH-1000XM5 Headphones"
    result = None

    if request.method == "POST":
        review = request.form.get("review", "").strip()
        product = request.form.get("product", "Custom Product").strip()

        if review:
            cleaned = clean_text(review)
            vec = vectorizer.transform([cleaned])
            sentiment = model.predict(vec)[0]

            probs_dict = {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0}
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vec)[0]
                for cls, p in zip(model.classes_, probs):
                    probs_dict[cls] = round(float(p) * 100, 1)

            confidence = max(probs_dict.values())
            stars = 5 if sentiment == "Positive" and confidence > 75 else (
                4 if sentiment == "Positive" else (3 if sentiment == "Neutral" else (
                    1 if confidence > 75 else 2
                ))
            )
            pos_drivers, neg_drivers = get_keyword_drivers(cleaned)

            result = {
                "sentiment": sentiment,
                "confidence": confidence,
                "probs": probs_dict,
                "stars": stars,
                "pos_drivers": pos_drivers,
                "neg_drivers": neg_drivers,
                "word_count": len(review.split()),
            }

            history_log.insert(0, {
                "product": product,
                "snippet": review[:65] + ("..." if len(review) > 65 else ""),
                "sentiment": sentiment,
                "confidence": confidence,
                "stars": stars,
            })
            del history_log[5:]  # Keep latest 5

    return render_template(
        "index.html",
        review=review,
        product=product,
        result=result,
        history=history_log,
        model_name=artifact["model_name"],
    )


if __name__ == "__main__":
    app.run(debug=True)