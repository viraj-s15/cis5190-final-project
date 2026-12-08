# Only for v9

import sys
from pathlib import Path
from urllib.parse import urlparse

import gradio as gr
import torch

V9 = Path(__file__).resolve().parent / "v9"
sys.path.insert(0, str(V9))

from model import NewsClassifier

model = NewsClassifier(weights_path=str(V9 / "model.pt"))
model.eval()


def classify(link: str) -> dict[str, float]:
    # remove domain
    path = urlparse(link.strip()).path
    with torch.no_grad():
        probs = model.logits_for_texts([path]).exp()[0].tolist()
    return dict(zip(model.label_names, probs))


gr.Interface(
    fn=classify,
    inputs=gr.Textbox(label="Link"),
    outputs=gr.Label(label="Predicted source"),
    title="Fox News or NBC?",
).launch()
