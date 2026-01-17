import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

def load_data():
    df = pd.read_csv("../data/IMDB Dataset.csv")
    df["review"] = df["review"].apply(clean_text)
    df["sentiment"] = df["sentiment"].map({"positive": 1, "negative": 0})

    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df["review"]).toarray()
    y = df["sentiment"].values

    return X, y, vectorizer