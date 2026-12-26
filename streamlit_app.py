import os
import json
import torch
import torch.nn as nn
import streamlit as st

from transformers import AutoTokenizer, AutoModel

MODEL_DIR = "NLP_Deployment"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

@st.cache_resource
def load_model():

    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        metadata = json.load(f)

    categories = metadata["categories"]
    emb_dim = metadata["embedding_dim"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    backbone = AutoModel.from_pretrained(
        MODEL_DIR,
        use_safetensors=True
    ).to(device)

    backbone.eval()

    clf_head = nn.Sequential(
        nn.LayerNorm(emb_dim),
        nn.Linear(emb_dim, 128),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(128, len(categories))
    ).to(device)

    state = torch.load(
        os.path.join(MODEL_DIR, "classifier_head.pth"),
        map_location=device,
        weights_only=True
    )

    clf_head.load_state_dict(state)
    clf_head.eval()

    return tokenizer, backbone, clf_head, categories, metadata


tokenizer, backbone, clf_head, categories, metadata = load_model()


def predict_text(text):

    enc = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=metadata["max_length"],
        return_tensors="pt"
    )

    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():

        output = backbone(**enc).last_hidden_state

        mask = enc["attention_mask"].unsqueeze(-1).float()

        embedding = (
            (output * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )

        probabilities = torch.softmax(
            clf_head(embedding), dim=1
        )[0]

    return {
        categories[i]: float(probabilities[i])
        for i in range(len(categories))
    }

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
/* Compact themed message input */
.stChatInput textarea {
    background-color: #17243A !important;
    color: #FFFFFF !important;
    border: 1px solid #C49A36 !important;
    border-radius: 10px !important;
}

.stChatInput textarea::placeholder {
    color: #AAB8CC !important;
}

.stChatInput button {
    background-color: #2563EB !important;
    color: white !important;
}

.stChatInput {
    border-color: #C49A36 !important;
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

st.markdown("### Enter Your Email or Message")

user_text = st.chat_input(
    "Type or paste your email message here..."
)

if user_text:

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
