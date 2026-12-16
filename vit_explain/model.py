"""Loading the pretrained ViT and preparing images for it.

Model: ViT-B/16 (timm `vit_base_patch16_224`), pretrained on ImageNet-21k and
fine-tuned on ImageNet-1k at 224x224. 16x16 patches -> a 14x14 grid of 196
patch tokens, plus one [CLS] token = 197 tokens. 12 blocks, 12 heads each.
"""
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from timm.data import ImageNetInfo
from torchvision import transforms

IMG_SIZE = 224
# This checkpoint was trained with mean = std = 0.5 (pixels scaled to [-1, 1]),
# not the usual ImageNet mean/std. Using the wrong values quietly hurts accuracy.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

_IMAGENET = ImageNetInfo()


def load_model(weights_path: str | None = None) -> torch.nn.Module:
    """Return the ViT in eval mode, set up so attention maps can be read.

    weights_path: optional local .pth file. If omitted, timm downloads the
    pretrained weights from the Hugging Face Hub.
    """
    if weights_path:
        model = timm.create_model("vit_base_patch16_224", pretrained=False)
        state = torch.load(weights_path, map_location="cpu")
        from timm.models.vision_transformer import checkpoint_filter_fn
        model.load_state_dict(checkpoint_filter_fn(state, model))
    else:
        # Pin the exact checkpoint (Google's original ViT-B/16) so results are
        # reproducible; plain "vit_base_patch16_224" would pick a newer one.
        model = timm.create_model("vit_base_patch16_224.orig_in21k_ft_in1k", pretrained=True)

    # timm computes attention with a fused kernel (scaled_dot_product_attention)
    # by default. That kernel never materialises the attention matrix, so there
    # is nothing to hook. Switching to the explicit path gives the same output
    # but exposes softmax(QK^T / sqrt(d)) for our hooks.
    for block in model.blocks:
        block.attn.fused_attn = False

    return model.eval()


# Resize then centre-crop, the same as the model's own evaluation pipeline
# (crop_pct = 0.9 -> resize shorter side to 224 / 0.9 = 248, crop 224).
_resize_crop = transforms.Compose([
    transforms.Resize(int(IMG_SIZE / 0.9), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
])
_to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_image(path: str | Path) -> tuple[np.ndarray, torch.Tensor]:
    """Return (cropped RGB image as uint8 array, normalised 1x3x224x224 tensor).

    The heatmap is drawn on the cropped image, because that crop is exactly
    what the model saw.
    """
    img = _resize_crop(Image.open(path).convert("RGB"))
    return np.asarray(img), _to_tensor(img).unsqueeze(0)


def class_name(idx: int) -> str:
    return _IMAGENET.index_to_description(idx).split(",")[0]


def find_class(name: str) -> int:
    """Look up an ImageNet class index by (part of) its name, e.g. 'tabby'."""
    name = name.lower()
    for i in range(1000):
        if name in _IMAGENET.index_to_description(i).lower():
            return i
    raise ValueError(f"No ImageNet class matches '{name}'")
