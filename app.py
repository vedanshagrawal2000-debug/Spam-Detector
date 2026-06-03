import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Page config
st.set_page_config(page_title="Spam Detector", page_icon="🚨")

# Title
st.title("🚨 Spam Message Detector")
st.write("Type any message below to check if it's spam or not!")

# Load and train model
@st.cache_resource
def train_model():
    df = pd.read_csv('spam.csv', encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    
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

model, vectorizer, accuracy = train_model()

# Show accuracy
st.info(f"Model Accuracy: {accuracy * 100:.2f}%")

# User input
user_input = st.text_area("Your Message:", placeholder="Type a message here...")

if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message!")
    else:
        vec = vectorizer.transform([user_input])
        result = model.predict(vec)[0]
        if result == 1:
            st.error("🚨 SPAM detected!")
        else:
            st.success("✅ NOT Spam - Looks safe!")