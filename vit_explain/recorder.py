"""Forward hooks that record what the explanation methods need.

For every block we record the attention matrix A = softmax(QK^T/sqrt(d)),
shape (heads, 197, 197), and its gradient w.r.t. the target class score.
For Grad-CAM we also record the token features entering the last block's
attention (output of blocks[-1].norm1), shape (197, 768), and their gradient.

We hook `attn.attn_drop` because, in timm's explicit attention path, its input
and output are exactly the post-softmax attention matrix (dropout does nothing
in eval mode). Hooks read tensors without changing the model's maths.
"""
import torch


class Recorder:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.attns: list[torch.Tensor] = []
        self.tokens: torch.Tensor | None = None
        self._handles = []

        for block in model.blocks:
            self._handles.append(block.attn.attn_drop.register_forward_hook(self._save_attn))
        self._handles.append(model.blocks[-1].norm1.register_forward_hook(self._save_tokens))

    def _save_attn(self, module, inputs, output):
        if output.requires_grad:
            output.retain_grad()  # keep .grad on this non-leaf tensor after backward()
        self.attns.append(output)

    def _save_tokens(self, module, inputs, output):
        if output.requires_grad:
            output.retain_grad()
        self.tokens = output

    def run(self, x: torch.Tensor, target: int | None = None) -> dict:
        """Forward + backward for one image.

        Returns the predicted class, the target class, per-layer attention and
        attention gradients (batch dim removed), and the last-block tokens and
        their gradient.
        """
        self.attns = []
        self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)  # makes every activation part of the graph

        logits = self.model(x)
        pred = int(logits.argmax(1))
        target = pred if target is None else target
        # Backpropagate the raw logit, not the softmax probability: softmax
        # couples all classes, so its gradient also reflects "evidence against
        # the other 999 classes". The logit isolates evidence for this class.
        logits[0, target].backward()

        return {
            "logits": logits.detach()[0],
            "pred": pred,
            "target": target,
            "attns": [a.detach()[0] for a in self.attns],
            "attn_grads": [a.grad.detach()[0] for a in self.attns],
            "tokens": self.tokens.detach()[0],
            "token_grads": self.tokens.grad.detach()[0],
        }

    def remove(self):
        for h in self._handles:
            h.remove()
