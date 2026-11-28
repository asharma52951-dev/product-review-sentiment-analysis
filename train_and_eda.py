import os
import re
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from gensim.models import Word2Vec

warnings.filterwarnings("ignore")

# Ensure required NLTK resources are downloaded
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)


# ==========================================
# 1. DATA LOADING & SAMPLE FALLBACK
# ==========================================
def load_dataset(csv_path=None):
    """
    Loads a product review CSV with 'review_text' and 'rating' (or 'sentiment') columns.
    Falls back to a built-in realistic product review dataset if no file is provided.
    """
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded dataset from {csv_path} with {len(df)} rows.")
    else:
        print("No external CSV provided. Generating built-in Product Reviews dataset...")
        samples = [
            # Positive reviews
            ("Absolutely love this wireless headset! Battery lasts over 30 hours and sound is crystal clear.", 5),
            ("Great build quality for the price. Fast delivery and neat packaging.", 5),
            ("The laptop stand is super sturdy and fixed my neck pain completely. Highly recommend!", 5),
            ("Works as advertised. Easy setup and smooth performance right out of the box.", 4),
            ("Very satisfied with this coffee maker. Brews fast and stays hot for hours.", 5),
            ("Good value for money. Camera clarity in daylight is impressive.", 4),
            ("Lightweight, comfortable running shoes. Wore them for a 10k with zero blisters.", 5),
            ("Customer support was helpful and the product itself is top notch.", 5),
            ("Solid blender, crushes ice effortlessly without making too much noise.", 4),
            ("Exceeded my expectations! Best budget smartwatch I have owned so far.", 5),
            ("Clean design, responsive touch screen, and reliable Bluetooth connection.", 4),
            ("Fabric feels soft and premium even after multiple washes. Worth every penny.", 5),
            # Negative reviews
            ("Terrible product. Stopped working after just three days of normal use.", 1),
            ("Complete waste of money. Cheap plastic feel and the charging port is loose.", 1),
            ("Very disappointed. Battery drains in two hours and the device overheats badly.", 1),
            ("Not worth the price at all. Sound is muffled and microphone barely picks up voice.", 2),
            ("Arrived damaged with missing accessories. Returning it immediately.", 1),
            ("Poor quality stitching, tore apart within a week. Do not buy this.", 1),
            ("Misleading description! The screen resolution is blurry and colors look washed out.", 2),
            ("Fails to connect to Wi-Fi consistently. Frustrating user experience.", 2),
            ("Worst purchase ever. Loud motor noise and smells like burning plastic.", 1),
            ("Sizing is completely off and the material feels rough and uncomfortable.", 2),
            ("Stopped charging after a month and customer service never replied.", 1),
            ("Overpriced junk. Much better alternatives available at half this cost.", 1),
            # Neutral reviews
            ("It is okay for basic daily tasks, nothing extraordinary though.", 3),
            ("Average quality. Does the job fine, but battery life could be better.", 3),
            ("Decent product for the price, though shipping took longer than expected.", 3),
            ("Works fine so far, let us see how long it lasts over the next few months.", 3),
            ("Good features overall, however the user manual is confusing.", 3),
            ("Neither great nor terrible. Meets basic expectations.", 3),
        ]
        # Expand dataset for meaningful train/test split and Word2Vec training
        expanded = samples * 25
        rng = np.random.default_rng(42)
        rows = []
        prefixes = ["", "Honestly, ", "Overall, ", "To be fair, ", "In my experience, "]
        suffixes = ["", " Would buy again.", " Think twice before ordering.", " Just average."]
        for text, rating in expanded:
            mod_text = f"{rng.choice(prefixes)}{text}{rng.choice(suffixes)}"
            rows.append({"review_text": mod_text.strip(), "rating": rating})
        df = pd.DataFrame(rows)

    df.dropna(subset=["review_text"], inplace=True)
    df.drop_duplicates(subset=["review_text", "rating"], inplace=True)

    # Map ratings (1-5) to Sentiment labels if 'sentiment' column doesn't exist
    if "sentiment" not in df.columns:
        def map_rating(r):
            if r >= 4:
                return "Positive"
            elif r <= 2:
                return "Negative"
            return "Neutral"

        df["sentiment"] = df["rating"].apply(map_rating)

    return df.reset_index(drop=True)


# ==========================================
# 2. TEXT PREPROCESSING (NEGATION-AWARE)
# ==========================================
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never", "neither", "but", "however"}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|<.*?>", " ", text)  # Remove URLs & HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)               # Keep alphabetic characters
    tokens = text.split()
    cleaned_tokens = [
        lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in stop_words and len(tok) > 1
    ]
    return " ".join(cleaned_tokens)


# ==========================================
# 3. EDA & HYPOTHESIS TESTING
# ==========================================
def run_eda_and_hypothesis_testing(df: pd.DataFrame):
    print("\n--- STEP 3: EDA & HYPOTHESIS TESTING ---")
    df["word_count"] = df["review_text"].apply(lambda x: len(str(x).split()))
    df["char_count"] = df["review_text"].apply(lambda x: len(str(x)))

    print("\nSentiment Distribution:")
    print(df["sentiment"].value_counts())

    print("\nAverage Word Count by Sentiment:")
    print(df.groupby("sentiment")["word_count"].describe()[["count", "mean", "std", "50%"]])

    # Plot 1: Sentiment Distribution
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x="sentiment", order=["Positive", "Neutral", "Negative"], palette="viridis")
    plt.title("Product Review Sentiment Distribution")
    plt.xlabel("Sentiment Class")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig("outputs/sentiment_distribution.png", dpi=150)
    plt.close()

    # Plot 2: Review Word Count by Sentiment
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="sentiment", y="word_count", order=["Positive", "Neutral", "Negative"], palette="Set2")
    plt.title("Review Word Count Distribution by Sentiment")
    plt.xlabel("Sentiment Class")
    plt.ylabel("Word Count")
    plt.tight_layout()
    plt.savefig("outputs/word_count_boxplot.png", dpi=150)
    plt.close()

    # Hypothesis Test:
    # H0: Mean word count of Negative reviews == Mean word count of Positive reviews
    # H1: Mean word count of Negative reviews != Mean word count of Positive reviews
    pos_lengths = df[df["sentiment"] == "Positive"]["word_count"]
    neg_lengths = df[df["sentiment"] == "Negative"]["word_count"]
    t_stat, p_val = stats.ttest_ind(neg_lengths, pos_lengths, equal_var=False)

    print("\nHypothesis Test (Two-Sample Welch's t-test on Review Length):")
    print(f"Positive Mean Length: {pos_lengths.mean():.2f} words | Negative Mean Length: {neg_lengths.mean():.2f} words")
    print(f"t-statistic = {t_stat:.4f}, p-value = {p_val:.4e}")
    if p_val < 0.05:
        print("Result: Reject H0 — Significant difference in review length between Positive and Negative reviews.")
    else:
        print("Result: Fail to reject H0 — No statistically significant difference in review length.")


# ==========================================
# 4. FEATURE EXTRACTION & MODEL COMPARISON
# ==========================================
def get_avg_word2vec(texts, w2v_model, vector_size=100):
    vectors = []
    for text in texts:
        tokens = text.split()
        valid_vecs = [w2v_model.wv[t] for t in tokens if t in w2v_model.wv]
        if valid_vecs:
            vectors.append(np.mean(valid_vecs, axis=0))
        else:
            vectors.append(np.zeros(vector_size))
    return np.array(vectors)


def train_and_evaluate(df: pd.DataFrame):
    print("\n--- STEP 4: MODEL TRAINING & EVALUATION ---")
    df["cleaned_text"] = df["review_text"].apply(clean_text)

    X = df["cleaned_text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Vectorizers: BoW and TF-IDF
    bow_vec = CountVectorizer(ngram_range=(1, 2), max_features=5000)
    X_train_bow = bow_vec.fit_transform(X_train)
    X_test_bow = bow_vec.transform(X_test)

    tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    X_train_tfidf = tfidf_vec.fit_transform(X_train)
    X_test_tfidf = tfidf_vec.transform(X_test)

    # Word2Vec Dense Embeddings
    tokenized_train = [t.split() for t in X_train]
    w2v_model = Word2Vec(sentences=tokenized_train, vector_size=100, window=5, min_count=1, workers=2, seed=42)
    X_train_w2v = get_avg_word2vec(X_train, w2v_model, 100)
    X_test_w2v = get_avg_word2vec(X_test, w2v_model, 100)

    experiments = [
        ("Logistic Regression", "BoW", LogisticRegression(max_iter=1000, random_state=42), X_train_bow, X_test_bow),
        ("Naive Bayes", "BoW", MultinomialNB(), X_train_bow, X_test_bow),
        ("SVM (LinearSVC)", "BoW", CalibratedClassifierCV(LinearSVC(random_state=42)), X_train_bow, X_test_bow),
        ("Logistic Regression", "TF-IDF", LogisticRegression(max_iter=1000, random_state=42), X_train_tfidf, X_test_tfidf),
        ("Naive Bayes", "TF-IDF", MultinomialNB(), X_train_tfidf, X_test_tfidf),
        ("SVM (LinearSVC)", "TF-IDF", CalibratedClassifierCV(LinearSVC(random_state=42)), X_train_tfidf, X_test_tfidf),
        ("Neural Network (MLP)", "Word2Vec", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42), X_train_w2v, X_test_w2v),
    ]

    results = []
    best_f1 = -1.0
    best_artifact = None

    for model_name, feat_name, clf, X_tr, X_te in experiments:
        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_te)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        results.append({
            "Model": model_name,
            "Features": feat_name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
        })

        # Track best TF-IDF model for web app deployment
        if feat_name == "TF-IDF" and f1 > best_f1:
            best_f1 = f1
            best_artifact = {
                "model_name": f"{model_name} ({feat_name})",
                "model": clf,
                "vectorizer": tfidf_vec,
                "labels": sorted(y.unique().tolist()),
            }

    results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False)
    print("\n=== MODEL COMPARISON SUMMARY ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("outputs/model_comparison.csv", index=False)

    # Detailed Report & Confusion Matrix for the Best Model
    best_model = best_artifact["model"]
    best_preds = best_model.predict(X_test_tfidf)
    print(f"\n=== CLASSIFICATION REPORT: {best_artifact['model_name']} ===")
    print(classification_report(y_test, best_preds, zero_division=0))

    cm = confusion_matrix(y_test, best_preds, labels=["Positive", "Neutral", "Negative"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Positive", "Neutral", "Negative"],
        yticklabels=["Positive", "Neutral", "Negative"],
    )
    plt.title(f"Confusion Matrix - {best_artifact['model_name']}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()

    # Save model bundle for Streamlit app
    joblib.dump(best_artifact, "models/sentiment_pipeline.joblib")
    print("\nSaved best model artifact to models/sentiment_pipeline.joblib")


if __name__ == "__main__":
    # Replace None with "data/your_product_reviews.csv" if using an external Kaggle/Amazon CSV
    CSV_PATH = None
    dataframe = load_dataset(CSV_PATH)
    run_eda_and_hypothesis_testing(dataframe)
    train_and_evaluate(dataframe)