from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "sentiment.pkl"

def train_and_save():
    texts = [
        "I loved this movie, fantastic acting",
        "Terrible plot and boring scenes",
        "It was great and I’d watch again",
        "Worst thing I’ve seen this year",
        "Absolutely brilliant, must watch",
        "I hated every minute of it",
    ]
    y = [1, 0, 1, 0, 1, 0]  # 1 = positive, 0 = negative

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(min_df=1, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    pipe.fit(texts, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    return MODEL_PATH

def load_model():
    if not MODEL_PATH.exists():
        train_and_save()
    return joblib.load(MODEL_PATH)
