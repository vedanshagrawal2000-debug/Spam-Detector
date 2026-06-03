# model.py
# Responsible for training the ML model and making predictions

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from preprocess import load_data

def train():
    """Train the Naive Bayes classifier and return model, vectorizer, accuracy"""
    df = load_data()

    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df['message'])
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    return model, vectorizer, acc

def predict(model, vectorizer, message):
    """Predict whether a given message is spam or not"""
    vec = vectorizer.transform([message])
    result = model.predict(vec)[0]
    return "SPAM 🚨" if result == 1 else "NOT SPAM ✅"