"""Explain one ViT prediction and save a side-by-side figure.

Examples:
    python explain.py images/dog.jpg
    python explain.py images/both.png --target "tabby"      # explain a chosen class
    python explain.py images/both.png --target "bull mastiff" --out outputs/both_dog.png
"""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from vit_explain import METHODS, Recorder, class_name, find_class, load_image, load_model, overlay


def explain(model, image_path, target=None):
    image, x = load_image(image_path)
    rec = Recorder(model)
    t0 = time.perf_counter()
    data = rec.run(x, target)
    t_pass = time.perf_counter() - t0
    rec.remove()
    maps = {name: fn(data) for name, fn in METHODS.items()}
    return image, data, maps, t_pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--target", help="ImageNet class name (or part of it) to explain; default = predicted class")
    p.add_argument("--weights", help="local .pth weights; default downloads from the Hugging Face Hub")
    p.add_argument("--out", help="output path; default outputs/<image>_explained.png")
    args = p.parse_args()

    model = load_model(args.weights)
    target = find_class(args.target) if args.target else None
    image, data, maps, t_pass = explain(model, args.image, target)

    probs = data["logits"].softmax(0)
    top5 = probs.topk(5)
    print(f"Top-5 for {args.image}:")
    for pr, idx in zip(top5.values, top5.indices):
        print(f"  {class_name(int(idx)):<25} {pr:.3f}")
    tgt = data["target"]
    print(f"Explaining class: {class_name(tgt)} (p={probs[tgt]:.3f}); forward+backward {t_pass*1000:.0f} ms")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    axes[0].imshow(image)
    axes[0].set_title(f"Input (model's 224x224 crop)\npred: {class_name(data['pred'])}", fontsize=10)
    for ax, (name, cam) in zip(axes[1:], maps.items()):
        ax.imshow(overlay(image, cam))
        ax.set_title(f"{name}\nfor '{class_name(tgt)}'", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()

    out = Path(args.out or f"outputs/{Path(args.image).stem}_explained.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    main()
