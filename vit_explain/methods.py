"""Three explanation methods, written from scratch.

Each returns a 14x14 tensor: one relevance score per 16x16 image patch.

1. attention_rollout  - follows how information flows from the patches to the
                        [CLS] token through all 12 layers. No gradients, so it
                        is the SAME for every class.
2. vit_gradcam        - classic Grad-CAM, adapted to ViT by reshaping the 196
                        patch tokens back into a 14x14 grid.
3. grad_rollout       - rollout where each attention map is first weighted by
                        its gradient for the target class (Chefer et al., 2021,
                        "Generic Attention-model Explainability"). Class-
                        specific and uses every layer.
"""
import torch

GRID = 14  # 224 / 16


def _cls_to_patches(R: torch.Tensor) -> torch.Tensor:
    """Row 0 of a token-to-token relevance matrix = how much each token feeds
    the [CLS] token. Drop column 0 (CLS itself), reshape 196 -> 14x14."""
    return R[0, 1:].reshape(GRID, GRID)


def attention_rollout(rec: dict) -> torch.Tensor:
    """Abnar & Zuidema (2020).

    Each block computes  x_out = x + Attention(x), so a token keeps its own
    value through the skip connection AND mixes in other tokens. We model one
    layer as  0.5 * A + 0.5 * I  (half from attention, half from the residual)
    and multiply the layers together to trace information all the way from
    the input patches to the final [CLS] token.
    """
    attns = rec["attns"]
    n = attns[0].shape[-1]
    eye = torch.eye(n)
    R = eye.clone()
    for A in attns:              # layer 1 -> layer 12
        A = A.mean(0)            # average the 12 heads -> (197, 197)
        A = 0.5 * A + 0.5 * eye  # account for the residual connection
        A = A / A.sum(-1, keepdim=True)  # keep each row a distribution
        R = A @ R                # compose with the layers below
    return _cls_to_patches(R)


def vit_gradcam(rec: dict) -> torch.Tensor:
    """Grad-CAM (Selvaraju et al., 2017) adapted to ViT.

    A CNN's last conv layer gives a (channels, H, W) feature map. A ViT has no
    spatial map, only a sequence of 197 tokens of 768 dims. But the 196 patch
    tokens still correspond one-to-one to image patches, so dropping [CLS] and
    reshaping to (14, 14, 768) gives a feature map Grad-CAM can use.

    Which layer: the input to the LAST block's attention (blocks[-1].norm1).
    Not the final block's output: the classifier reads only the [CLS] token,
    so the gradient on the final patch tokens is exactly zero. One block
    earlier, the patches still reach [CLS] through the last attention layer.
    """
    acts = rec["tokens"][1:]        # (196, 768), [CLS] dropped
    grads = rec["token_grads"][1:]  # (196, 768)
    weights = grads.mean(0)         # one importance weight per channel (= global-average-pooled gradient)
    cam = (acts * weights).sum(-1)  # weighted sum of channels at every patch
    cam = cam.clamp(min=0)          # ReLU: keep only evidence FOR the class
    return cam.reshape(GRID, GRID)


def grad_rollout(rec: dict) -> torch.Tensor:
    """Gradient-weighted attention rollout (Chefer, Gur & Wolf, ICCV 2021).

    Plain rollout averages heads equally, but some heads matter for this class
    and some don't. Multiplying each attention map by its gradient (grad * A)
    keeps the attention that actually raises the target score. ReLU drops
    negative (counter-evidence) parts. Then the layers are accumulated with
    R <- R + A_bar @ R, where the '+ R' plays the role of the residual
    connection.
    """
    n = rec["attns"][0].shape[-1]
    R = torch.eye(n)
    for A, G in zip(rec["attns"], rec["attn_grads"]):
        A_bar = (G * A).clamp(min=0).mean(0)  # class-weighted, positive, head-averaged
        R = R + A_bar @ R
    return _cls_to_patches(R)


METHODS = {
    "Attention Rollout": attention_rollout,
    "ViT Grad-CAM": vit_gradcam,
    "Gradient-weighted Rollout": grad_rollout,
}
