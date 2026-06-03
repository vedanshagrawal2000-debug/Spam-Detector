# app.py
# Responsible for rendering the Streamlit UI

import streamlit as st
from model import train, predict

st.set_page_config(page_title="Spam Detector", page_icon="🚨")
st.title("🚨 Spam Message Detector")
st.write("Enter a message below to check if it is spam or not.")

@st.cache_resource
def load_model():
    """Load and cache the trained model"""
    return train()

model, vectorizer, accuracy = load_model()

st.info(f"Model Accuracy: {accuracy * 100:.2f}%")

user_input = st.text_area("Your Message:", placeholder="Type a message here...")

if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        result = predict(model, vectorizer, user_input)
        if "SPAM" in result:
            st.error(result)
        else:
            st.success(result)