"""How do we know a heatmap is CORRECT, and not just a pretty picture?

Four checks, all written from scratch:

1. Deletion / insertion (Petsiuk et al., 2018, "RISE").
   Remove the patches the map calls most important first. If the map is
   faithful, the class probability should collapse fast (low deletion AUC).
   Or start from a blurred image and put the most important patches back
   first: the probability should recover fast (high insertion AUC).
   Every method is compared to a RANDOM patch order. A method that can't
   beat random is not explaining anything.

2. Model randomization sanity check (Adebayo et al., 2018, "Sanity Checks
   for Saliency Maps"). Replace the trained weights with random ones, from
   the top layer down. A map that really depends on what the model learned
   must change. If it doesn't, it's just an edge detector.

3. Class sensitivity. On an image containing a cat AND a dog, explain
   "tiger cat" and "bull mastiff". A class-specific method must give
   different maps.

4. Speed. Time per explanation on this machine.

Run:  python evaluate.py [--weights path] [--quick]
Writes outputs/results.json and figures in outputs/.
"""
import argparse
import copy
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from scipy.stats import spearmanr

from vit_explain import METHODS, Recorder, class_name, find_class, load_image, load_model, overlay

GRID, PATCH = 14, 16
N_PATCHES = GRID * GRID
OUT = Path("outputs")


# ---------------------------------------------------------------- helpers
def explain_all(model, x, target=None):
    rec = Recorder(model)
    data = rec.run(x, target)
    rec.remove()
    return data, {name: fn(data) for name, fn in METHODS.items()}


def patch_mask(order: torch.Tensor, k: int) -> torch.Tensor:
    """224x224 mask that is 1 on the k first patches of `order`, 0 elsewhere."""
    m = torch.zeros(N_PATCHES)
    m[order[:k]] = 1
    m = m.reshape(GRID, GRID)
    return m.repeat_interleave(PATCH, 0).repeat_interleave(PATCH, 1)


@torch.no_grad()
def perturbation_curves(model, x, target, order, step):
    """Return (fractions, deletion_probs, insertion_probs) for one patch order."""
    ks = list(range(0, N_PATCHES + 1, step))
    if ks[-1] != N_PATCHES:
        ks.append(N_PATCHES)
    masks = torch.stack([patch_mask(order, k) for k in ks])[:, None]  # (S,1,224,224)

    gray = torch.zeros_like(x)  # 0 after normalisation = mid-gray pixel
    blurred = TF.gaussian_blur(x, kernel_size=51, sigma=15.0)

    deletion = x * (1 - masks) + gray * masks       # important patches -> gray
    insertion = blurred * (1 - masks) + x * masks   # important patches -> revealed

    probs = []
    for batch in (deletion, insertion):
        p = torch.cat([model(b).softmax(1)[:, target] for b in batch.split(25)])
        probs.append(p.numpy())
    return np.array(ks) / N_PATCHES, probs[0], probs[1]


def auc(xs, ys):
    return float(np.trapezoid(ys, xs))


def randomize_(module):
    """Re-initialise a module's weight matrices in place (same init as ViT
    training). These hold ~99.9% of the learned parameters; biases and
    LayerNorm scales are left as they are."""
    for p in module.parameters():
        if p.dim() > 1:
            torch.nn.init.trunc_normal_(p, std=0.02)


# ---------------------------------------------------------------- 1. faithfulness
def run_faithfulness(model, images, step, n_random):
    results = {m: {"deletion": [], "insertion": []} for m in [*METHODS, "Random"]}
    curves = {m: {"deletion": [], "insertion": []} for m in results}
    for path in images:
        _, x = load_image(path)
        data, maps = explain_all(model, x)
        target = data["pred"]
        orders = {m: torch.argsort(cam.flatten(), descending=True) for m, cam in maps.items()}
        for m, order in orders.items():
            fr, d, i = perturbation_curves(model, x, target, order, step)
            results[m]["deletion"].append(auc(fr, d)); results[m]["insertion"].append(auc(fr, i))
            curves[m]["deletion"].append(d); curves[m]["insertion"].append(i)
        # random baseline, averaged over several shuffles
        g = torch.Generator().manual_seed(0)
        ds, ins = [], []
        for _ in range(n_random):
            fr, d, i = perturbation_curves(model, x, target, torch.randperm(N_PATCHES, generator=g), step)
            ds.append(d); ins.append(i)
        d, i = np.mean(ds, 0), np.mean(ins, 0)
        results["Random"]["deletion"].append(auc(fr, d)); results["Random"]["insertion"].append(auc(fr, i))
        curves["Random"]["deletion"].append(d); curves["Random"]["insertion"].append(i)
        print(f"  {Path(path).name:<22} pred={class_name(target):<18} "
              + "  ".join(f"{m.split()[0][:8]}: del {results[m]['deletion'][-1]:.3f} ins {results[m]['insertion'][-1]:.3f}"
                          for m in results))

    summary = {m: {k: float(np.mean(v)) for k, v in r.items()} for m, r in results.items()}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind in zip(axes, ["deletion", "insertion"]):
        for m in results:
            ax.plot(fr, np.mean(curves[m][kind], 0), label=f"{m} (AUC {summary[m][kind]:.3f})",
                    ls="--" if m == "Random" else "-", color="gray" if m == "Random" else None)
        ax.set_xlabel("fraction of patches " + ("removed" if kind == "deletion" else "revealed"))
        ax.set_ylabel("probability of predicted class")
        ax.set_title(f"{kind.capitalize()} ({'lower' if kind == 'deletion' else 'higher'} AUC is better)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "faithfulness_curves.png", dpi=110); plt.close(fig)
    return {"per_image": results, "mean": summary, "images": [Path(p).name for p in images]}


# ---------------------------------------------------------------- 2. sanity check
def run_randomization(model, images):
    stages = ["original", "head"] + [f"block {i}" for i in range(11, -1, -1)]
    corr = {m: np.zeros((len(images), len(stages))) for m in METHODS}
    for n, path in enumerate(images):
        _, x = load_image(path)
        data, ref = explain_all(model, x)
        target = data["pred"]
        rmodel = copy.deepcopy(model)
        torch.manual_seed(n)
        for s, stage in enumerate(stages):
            if stage == "head":
                randomize_(rmodel.head); randomize_(rmodel.norm)
            elif stage.startswith("block"):
                randomize_(rmodel.blocks[int(stage.split()[1])])
            _, maps = explain_all(rmodel, x, target)
            for m in METHODS:
                corr[m][n, s] = spearmanr(ref[m].flatten(), maps[m].flatten())[0]
        del rmodel
        print(f"  {Path(path).name}: done")

    fig, ax = plt.subplots(figsize=(9, 4))
    for m in METHODS:
        ax.plot(range(len(stages)), np.nanmean(corr[m], 0), marker="o", label=m)
    ax.set_xticks(range(len(stages))); ax.set_xticklabels(stages, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Spearman corr. with original map")
    ax.set_title("Model randomization (top layers first): a faithful map should decorrelate")
    ax.axhline(0, color="k", lw=0.5); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "sanity_randomization.png", dpi=110); plt.close(fig)
    return {"stages": stages, "mean_spearman": {m: np.nanmean(c, 0).round(3).tolist() for m, c in corr.items()}}


# ---------------------------------------------------------------- 3. class sensitivity
def run_class_sensitivity(model, path="images/both.png"):
    image, x = load_image(path)
    classes = {"tiger cat": find_class("tiger cat"), "bull mastiff": find_class("bull mastiff")}
    maps = {c: explain_all(model, x, idx)[1] for c, idx in classes.items()}

    out = {}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for r, c in enumerate(classes):
        axes[r, 0].imshow(image); axes[r, 0].set_title(f"explaining: '{c}'", fontsize=10)
        for j, m in enumerate(METHODS, 1):
            axes[r, j].imshow(overlay(image, maps[c][m])); axes[r, j].set_title(m, fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    for m in METHODS:
        out[m] = float(spearmanr(maps["tiger cat"][m].flatten(), maps["bull mastiff"][m].flatten())[0])
    fig.suptitle("Same image, two classes. Class-specific methods should change; rollout cannot.", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "class_sensitivity.png", dpi=110); plt.close(fig)
    return {"spearman_cat_vs_dog_map": out}


# ---------------------------------------------------------------- 4. speed
def run_speed(model, path, reps=5):
    _, x = load_image(path)
    rec = Recorder(model)
    rec.run(x)  # warm-up
    t_fwd, t_full = [], []
    for _ in range(reps):
        with torch.no_grad():
            rec.attns = []; t = time.perf_counter(); model(x); t_fwd.append(time.perf_counter() - t)
        t = time.perf_counter(); data = rec.run(x); t_full.append(time.perf_counter() - t)
    rec.remove()
    post = {}
    for m, fn in METHODS.items():
        t = time.perf_counter(); [fn(data) for _ in range(reps)]; post[m] = (time.perf_counter() - t) / reps
    return {
        "hardware": f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} CPU threads, no GPU",
        "forward_only_ms": round(1000 * float(np.median(t_fwd)), 1),
        "forward_backward_ms": round(1000 * float(np.median(t_full)), 1),
        "method_postprocess_ms": {m: round(1000 * v, 2) for m, v in post.items()},
    }


# ---------------------------------------------------------------- gallery
def make_gallery(model, images):
    fig, axes = plt.subplots(len(images), 4, figsize=(13, 3.3 * len(images)))
    for r, path in enumerate(images):
        image, x = load_image(path)
        data, maps = explain_all(model, x)
        p = data["logits"].softmax(0)[data["pred"]]
        axes[r, 0].imshow(image); axes[r, 0].set_title(f"{class_name(data['pred'])} ({p:.2f})", fontsize=10)
        for j, (m, cam) in enumerate(maps.items(), 1):
            axes[r, j].imshow(overlay(image, cam))
            if r == 0:
                axes[r, j].set_title(m, fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "gallery.png", dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--images", default="images")
    ap.add_argument("--quick", action="store_true", help="coarser curves, fewer random runs")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)

    model = load_model(args.weights)
    images = sorted(str(p) for p in Path(args.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    step, n_random = (14, 2) if args.quick else (4, 5)

    t0 = time.time()
    res = {}
    print("[1/5] gallery"); make_gallery(model, images)
    print("[2/5] class sensitivity"); res["class_sensitivity"] = run_class_sensitivity(model)
    print("[3/5] speed"); res["speed"] = run_speed(model, images[0])
    print("[4/5] model randomization sanity check"); res["randomization"] = run_randomization(model, images)
    print("[5/5] deletion / insertion"); res["faithfulness"] = run_faithfulness(model, images, step, n_random)
    res["settings"] = {"patch_step": step, "random_orders": n_random, "n_images": len(images),
                       "runtime_s": round(time.time() - t0)}

    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    print("\n=== Summary ===")
    print(f"{'method':<28}{'deletion AUC (lower=better)':>30}{'insertion AUC (higher=better)':>32}")
    for m, s in res["faithfulness"]["mean"].items():
        print(f"{m:<28}{s['deletion']:>30.3f}{s['insertion']:>32.3f}")
    print("cat-vs-dog map correlation:", res["class_sensitivity"]["spearman_cat_vs_dog_map"])
    print("speed:", res["speed"])


if __name__ == "__main__":
    main()
