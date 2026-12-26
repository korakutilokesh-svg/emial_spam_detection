
import os
import json
import torch
import torch.nn as nn
import streamlit as st

from transformers import AutoTokenizer, AutoModel

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧"
)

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


st.title("📧 Email Spam Detection")

st.write(
    "Enter an email or message to classify it "
    "using an ELECTRA Transformer model."
)

user_text = st.text_area(
    "Enter your message",
    placeholder="Type your email or message here..."
)

if st.button("Predict"):

    if user_text.strip():

        with st.spinner("Analyzing text..."):

            results = predict_text(user_text)

        predicted_class = max(results, key=results.get)
        confidence = results[predicted_class] * 100

        st.success(f"Prediction: {predicted_class}")

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.subheader("Class probabilities")
        st.bar_chart(results)

    else:
        st.warning("Please enter some text.")
