"""Correctness checks for the implementation. Run:  python test_checks.py [--weights path]"""
import argparse

import torch

from vit_explain import METHODS, Recorder, load_image, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--weights")
args = ap.parse_args()
model = load_model(args.weights)
_, x = load_image("images/both.png")

# 1. Turning off the fused kernel must not change the model's output.
with torch.no_grad():
    explicit = model(x)
    for b in model.blocks:
        b.attn.fused_attn = True
    fused = model(x)
    for b in model.blocks:
        b.attn.fused_attn = False
diff = (explicit - fused).abs().max().item()
assert diff < 1e-3, diff
print(f"[ok] explicit vs fused attention: max logit difference {diff:.2e}")

# 2. Hooked attention matrices are proper softmax outputs: 12 layers of (12, 197, 197), rows sum to 1.
rec = Recorder(model)
data = rec.run(x)
rec.remove()
A = torch.stack(data["attns"])
assert A.shape == (12, 12, 197, 197)
assert torch.allclose(A.sum(-1), torch.ones(1), atol=1e-4)
print("[ok] 12 attention maps of shape (12 heads, 197, 197), rows sum to 1")

# 3. Gradient on the FINAL block's patch tokens is exactly zero (the head reads only [CLS]),
#    which is why Grad-CAM must use an earlier layer.
final = {}

def keep(module, inputs, output):
    output.retain_grad()
    final["out"] = output

h = model.blocks[-1].register_forward_hook(keep)
model.zero_grad()
logits = model(x.clone().requires_grad_(True))
logits[0, logits.argmax()].backward()
h.remove()
g = final["out"].grad[0]
assert g[1:].abs().max() == 0 and g[0].abs().max() > 0
print("[ok] final-block patch-token gradients are exactly 0; only [CLS] gets gradient")

# 4. Every method returns a finite 14x14 map that is not constant.
for name, fn in METHODS.items():
    m = fn(data)
    assert m.shape == (14, 14) and torch.isfinite(m).all() and m.std() > 0, name
print("[ok] all methods return finite, non-constant 14x14 maps")
