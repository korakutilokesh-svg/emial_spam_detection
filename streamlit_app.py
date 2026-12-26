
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
""", unsafe_allow_html=True)

st.markdown("""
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