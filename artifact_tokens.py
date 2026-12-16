"""Extra finding: why some heatmaps light up random background patches.

Darcet et al. (2023, "Vision Transformers Need Registers") found that ViTs
repurpose a few low-information background patches as scratch space for
global information. Those tokens get a hidden-state norm ~10x larger than
normal and soak up a lot of attention, so attention-based maps light them
up even though they contain nothing relevant.

This script checks whether that happens in our model. For each image it:
  * measures the norm of every patch token entering the last block,
  * marks the 5 largest (the "artifact" candidates) on the image,
  * reports how much of the [CLS] token's last-layer attention they take,
  * reports where Gradient-weighted Rollout ranks them.

Run:  python artifact_tokens.py [--weights path]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch

from vit_explain import Recorder, grad_rollout, load_image, load_model, overlay

GRID, PATCH, K = 14, 16, 5


def analyse(model, path):
    image, x = load_image(path)
    resid = {}

    def save_input(module, inputs, output):
        resid["x"] = inputs[0].detach()  # must return None, or the hook would replace the block's output

    hook = model.blocks[-1].register_forward_hook(save_input)
    rec = Recorder(model)
    data = rec.run(x)
    rec.remove(); hook.remove()

    norms = resid["x"][0, 1:].norm(dim=-1)            # (196,)
    top = norms.topk(K).indices
    cls_attn = data["attns"][-1].mean(0)[0, 1:]       # last layer, CLS row, heads averaged
    gr = grad_rollout(data).flatten()
    ranks = [int((gr > gr[i]).sum()) for i in top]    # 0 = most relevant patch
    return {
        "image": image, "top": top, "map": grad_rollout(data),
        "norm_ratio": float(norms[top].mean() / norms.median()),
        "attn_share": float(cls_attn[top].sum() / cls_attn.sum()),
        "ranks": ranks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--images", nargs="+", default=["images/coffee.png", "images/chelsea.png", "images/rocket.png"])
    args = ap.parse_args()
    model = load_model(args.weights)

    fig, axes = plt.subplots(2, len(args.images), figsize=(4.2 * len(args.images), 8.6))
    for c, path in enumerate(args.images):
        r = analyse(model, path)
        print(f"{Path(path).name:<14} top-{K} norm = {r['norm_ratio']:.1f}x median | "
              f"take {r['attn_share']*100:.0f}% of CLS attention ({K/196*100:.1f}% of patches) | "
              f"rank in Grad-Rollout: {r['ranks']}")
        axes[0, c].imshow(r["image"])
        axes[0, c].set_title(f"{Path(path).stem}: {K} highest-norm tokens\n"
                             f"{r['norm_ratio']:.0f}x median norm, {r['attn_share']*100:.0f}% of CLS attention",
                             fontsize=9)
        for idx in r["top"].tolist():
            row, col = divmod(idx, GRID)
            axes[0, c].add_patch(mpatches.Rectangle((col * PATCH, row * PATCH), PATCH, PATCH,
                                                    fill=False, ec="lime", lw=2))
        axes[1, c].imshow(overlay(r["image"], r["map"]))
        axes[1, c].set_title("Gradient-weighted Rollout", fontsize=9)
        for idx in r["top"].tolist():
            row, col = divmod(idx, GRID)
            axes[1, c].add_patch(mpatches.Rectangle((col * PATCH, row * PATCH), PATCH, PATCH,
                                                    fill=False, ec="white", lw=1.5, ls="--"))
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/artifact_tokens.png", dpi=100)
    print("Saved outputs/artifact_tokens.png")


if __name__ == "__main__":
    main()
