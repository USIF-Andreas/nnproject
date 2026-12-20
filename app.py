import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "model_config.json"
WEIGHTS_PATH = ROOT / "best_efficientnet_b0.pth"

st.set_page_config(page_title="Scene Classifier", page_icon="🛰️")


def load_config() -> dict:
    """Load model preprocessing and class configuration from model_config.json."""
    if not CONFIG_PATH.exists():
        st.error("Missing `model_config.json`. Export it from Kaggle and place it next to `app.py`.")
        st.stop()
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def build_model(num_classes: int) -> nn.Module:
    """Build EfficientNet-B0 with the trained 3-layer MLP classifier head."""
    m = models.efficientnet_b0(weights=None)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_f, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(256, num_classes),
    )
    return m


@st.cache_resource
def load_model(num_classes: int) -> nn.Module:
    """Load trained weights onto CPU once and set the model to evaluation mode."""
    if not WEIGHTS_PATH.exists():
        st.error("Missing `best_efficientnet_b0.pth` next to `app.py`.")
        st.stop()
    m = build_model(num_classes)
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    m.load_state_dict(state)
    return m.eval()


def preprocess(img: Image.Image, size: tuple[int, int], mean: list[float], std: list[float]) -> torch.Tensor:
    """Resize with bilinear interpolation and normalize using training statistics."""
    to_input = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    resized = img.convert("RGB").resize(size, Image.BILINEAR)
    return to_input(resized).unsqueeze(0)


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run forward inference and return class probabilities."""
    return F.softmax(model(x), dim=1)[0]


cfg = load_config()
classes = cfg["classes"]
size = tuple(cfg["image_size"])
mean = cfg["mean"]
std = cfg["std"]

st.title("🛰️ Top-View Scene Classifier")

top_k = st.sidebar.slider("عدد التوقعات المعروضة", 1, min(5, len(classes)), min(3, len(classes)))

uploaded_file = st.file_uploader("اختار صورة", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="الصورة المرفوعة", use_container_width=True)

    model = load_model(len(classes))
    with st.spinner("بيتوقع..."):
        x = preprocess(img, size, mean, std)
        probs = predict(model, x)

    top_p, top_i = probs.topk(top_k)
    best_class = classes[top_i[0].item()]
    best_conf = top_p[0].item()

    st.subheader(f"التوقع: **{best_class}**")
    st.metric("الثقة", f"{best_conf:.1%}")
    if best_conf < 0.6:
        st.warning("الثقة منخفضة، الصورة ممكن تكون ملتبسة أو خارج نوع الداتا.")

    df = pd.DataFrame({
        "class": [classes[i.item()] for i in top_i],
        "probability": top_p.cpu().numpy(),
    }).set_index("class")
    st.bar_chart(df)
