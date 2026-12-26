import os
import json
import torch
import torch.nn as nn
import streamlit as st

from transformers import AutoTokenizer, AutoModel
st.markdown("""
<style>
.stApp {
    background: linear-gradient(
        135deg,
        #090B12,
        #101827,
        #0B1F3A
    );
}

.college-header {
    background: linear-gradient(
        110deg, #090B12, #172554
    );
    border: 1px solid #C49A36;
    border-radius: 14px;
    padding: 24px;
    text-align: center;
}

.college-header h2 {
    color: #DDBB62;
}

.college-header p {
    color: #CBD5E1;
}

.main-title {
    color: #DDBB62;
    text-align: center;
    font-size: 38px;
    font-weight: bold;
}
.stButton button {
    background: linear-gradient(
        90deg, #2563EB, #C49A36
    );
    color: white;
    border-radius: 10px;
    border: none;
}

.stButton button:hover {
    border: 1px solid #DDBB62;
    color: white;
}

.footer {
    color: #DDBB62;
    text-align: center;
    border-top: 1px solid #C49A36;
    padding: 20px;
}
</style>
<div class="college-header">
    <h2>VISWAM ENGINEERING COLLEGE</h2>
    <p>Department of Computer Science and Engineering</p>
    <p>5DYS WORKSHOP</p>
</div>

<div class="main-title">
    📧 Email Spam Detection
</div>

<div class="subtitle">
    AI-powered Email Classification using ELECTRA Transformer
</div>
""", unsafe_allow_html=True)


# Email input section
st.write("### Enter Your Email or Message")

user_text = st.text_area(
    "Message",
    placeholder="Type your email or message here...",
    height=150,
    label_visibility="collapsed"
)


# Prediction section
if st.button("Predict"):

    if user_text.strip():

        with st.spinner("Analyzing your message..."):
            results = predict_text(user_text)

        predicted_class = max(results, key=results.get)
        confidence = results[predicted_class] * 100

        st.success(f"Prediction: {predicted_class}")

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.subheader("Class Probabilities")
        st.bar_chart(results)

    else:
        st.warning("Please enter a message.")


# Footer
st.markdown("""
<div class="footer">
    Created by 5DYS Workshop<br>
    Viswam Engineering College
</div>
""", unsafe_allow_html=True)
