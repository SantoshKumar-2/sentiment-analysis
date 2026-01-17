from preprocess import load_data

X, y, vectorizer = load_data()

sample = ["This movie was fantastic"]
vec = vectorizer.transform(sample).toarray()

print("Input processed, ready for prediction")