"""Small web demo: upload an image, pick a class, see all three explanations.

Run:  python app.py [--weights path]   then open http://127.0.0.1:7860
"""
import argparse

import gradio as gr
import numpy as np
from PIL import Image

from vit_explain import METHODS, Recorder, class_name, find_class, load_model, overlay
from vit_explain.model import _resize_crop, _to_tensor

ap = argparse.ArgumentParser()
ap.add_argument("--weights")
args = ap.parse_args()
MODEL = load_model(args.weights)


def explain(img: np.ndarray, target_name: str):
    pil = _resize_crop(Image.fromarray(img).convert("RGB"))
    image, x = np.asarray(pil), _to_tensor(pil).unsqueeze(0)
    target = find_class(target_name) if target_name.strip() else None

    rec = Recorder(MODEL)
    data = rec.run(x, target)
    rec.remove()

    probs = data["logits"].softmax(0)
    top5 = {class_name(int(i)): float(p) for p, i in zip(*probs.topk(5))}
    maps = [(overlay(image, fn(data)), name) for name, fn in METHODS.items()]
    return top5, maps, f"Explaining: **{class_name(data['target'])}**"


with gr.Blocks(title="ViT Explainability") as demo:
    gr.Markdown("# Which pixels made the ViT decide?\nUpload an image. Leave the class empty to explain the top prediction, "
                "or type a class (e.g. `tabby`, `bull mastiff`) to explain that one.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="numpy", label="Image")
            cls = gr.Textbox(label="Class to explain (optional)")
            btn = gr.Button("Explain", variant="primary")
            top = gr.Label(label="Top-5 predictions")
        with gr.Column(scale=2):
            info = gr.Markdown()
            gallery = gr.Gallery(label="Explanations", columns=3, height="auto")
    btn.click(explain, [inp, cls], [top, gallery, info])
    gr.Examples([["images/both.png", "tabby"], ["images/both.png", "bull mastiff"], ["images/rocket.png", ""]], [inp, cls])

if __name__ == "__main__":
    demo.launch()
