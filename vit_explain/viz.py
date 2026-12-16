"""Turn a 14x14 relevance map into a heatmap drawn over the image."""
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F


def upsample(cam: torch.Tensor, size: int = 224) -> np.ndarray:
    """14x14 -> 224x224 with bilinear smoothing, rescaled to [0, 1].

    Min-max scaling only changes the display range. The ranking of patches
    (which is what evaluation uses) stays the same.
    """
    cam = F.interpolate(cam[None, None].float(), size=(size, size),
                        mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).numpy()


def overlay(image: np.ndarray, cam: torch.Tensor, alpha: float = 0.5) -> np.ndarray:
    """Blend a 'jet' heatmap (red = high relevance) over the uint8 RGB image."""
    heat = upsample(cam, image.shape[0])
    colored = matplotlib.colormaps["jet"](heat)[..., :3]
    out = (1 - alpha) * image / 255.0 + alpha * colored
    return (out * 255).astype(np.uint8)
