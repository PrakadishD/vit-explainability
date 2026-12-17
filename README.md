# Which image regions drive a Vision Transformer's prediction?

**Author:** Prakadish D · Sathyabama Institute of Science and Technology

Three class-relevance methods for a pretrained ViT, **implemented from scratch in PyTorch** (no Grad-CAM or interpretability library), plus a validation suite that measures whether the heatmaps are faithful.

![Same image, two classes](outputs/class_sensitivity.png)

## Quick start

```bash
pip install -r requirements.txt
python explain.py images/both.png                         # explain the top prediction
python explain.py images/both.png --target "bull mastiff" # explain any ImageNet class
python evaluate.py              # validation suite (~14 min on an 8-core laptop CPU; --quick for ~4 min)
python artifact_tokens.py       # extra analysis (see Findings)
python test_checks.py           # implementation correctness checks
python app.py                   # web demo at http://127.0.0.1:7860
```
Weights download automatically from the Hugging Face Hub. Pass `--weights file.pth` to use a local copy.

| File | Purpose |
|---|---|
| `vit_explain/model.py` | Load ViT-B/16, preprocessing, class names |
| `vit_explain/recorder.py` | Forward hooks that capture attention maps, tokens and their gradients |
| `vit_explain/methods.py` | The three methods (about 60 lines of core logic) |
| `vit_explain/viz.py` | Upsample the 14×14 map and overlay it on the image |
| `evaluate.py` | Deletion/insertion, randomization sanity check, class sensitivity, speed |

## Approach

**Model:** `vit_base_patch16_224.orig_in21k_ft_in1k` (timm), Google's original ViT-B/16 checkpoint, pinned so the results reproduce. It was pretrained on ImageNet-21k and fine-tuned on ImageNet-1k. A 224×224 image becomes 14×14 = 196 patch tokens plus one `[CLS]` token. It has 12 blocks with 12 heads each, and the classifier reads only `[CLS]`.

I implemented three methods so they can be compared, because one heatmap alone cannot tell you whether it's right:

1. **Attention Rollout** (Abnar & Zuidema, 2020). This traces how information flows from each patch to `[CLS]`. Each layer is modelled as `0.5·A + 0.5·I`, which accounts for the residual connection, and the 12 layers are multiplied together. No gradients are used.
2. **ViT Grad-CAM** (Selvaraju et al., 2017, adapted to ViT). The channel weights are the gradients of the class logit averaged over all patches. The map is ReLU(Σ weight · activation).
3. **Gradient-weighted Rollout** (Chefer et al., ICCV 2021). Each attention map is multiplied by its gradient for the target class. ReLU keeps positive evidence, heads are averaged, and the layers are accumulated with `R ← R + Ā·R`. **This is my recommended method.**

## How the methods were adapted to the ViT architecture

- **There is no spatial feature map.** A ViT works on a token sequence, not a C×H×W grid. The 196 patch tokens still map one-to-one to image patches, so I **drop `[CLS]` and reshape 196 → 14×14**. That turns the sequence back into a grid that Grad-CAM can use.
- **Choosing the layer.** The classifier reads only `[CLS]`, so the gradient on the *final* block's patch tokens is exactly zero, and Grad-CAM there gives an empty map. I use the input to the last block's attention (`blocks[-1].norm1`), where patch tokens still reach `[CLS]` through one attention layer.
- **The relevance comes from `[CLS]`.** For both rollouts, the heatmap is row 0 of the 197×197 token-relevance matrix: how much each patch contributes to `[CLS]`.
- **Residual connections.** Attention alone ignores the skip path `x + Attn(x)`. Rollout adds the identity (`0.5A + 0.5I`), and gradient rollout's `R + Ā·R` serves the same purpose.
- **Exposing attention.** timm uses a fused attention kernel that never stores the attention matrix. I set `fused_attn=False`, which gives the same outputs, and hook `attn_drop`. In eval mode its output is exactly softmax(QKᵀ/√d).

## Important decisions and assumptions

- **Backpropagate the logit, not the softmax.** Softmax couples all 1000 classes, so its gradient mixes in evidence *against* other classes.
- **Heads are averaged**, and only positive evidence is kept (ReLU). The question being answered is "what supports this class?"
- **Maps are drawn on the 224×224 centre crop the model actually saw.** That avoids misaligned heatmaps on the uncropped image.
- **Min-max normalisation is for display only.** All metrics use the raw patch ranking.
- **Assumptions.** The explanation describes the *model's* decision, not the ground truth: on `horses.jpg` the model predicts "worm fence". The default target is the predicted class. Patch-level (16 px) resolution is enough, because that is the model's own resolution.

## How I validated correctness

A heatmap that looks plausible is not proof, so I ran four measurable checks on 7 images (`outputs/results.json`).

**1. Faithfulness (deletion/insertion, Petsiuk et al. 2018).** Patches are removed in order of importance, 4 at a time, and the class probability is measured at each step. Every method is compared with the average of 5 random orders.

| Method | Deletion AUC ↓ | Insertion AUC ↑ |
|---|---|---|
| Random order (baseline) | 0.403 | 0.361 |
| Attention Rollout | 0.260 | 0.412 |
| ViT Grad-CAM | 0.271* | 0.395* |
| **Gradient-weighted Rollout** | **0.208** | **0.477** |

All three beat random. Gradient-weighted rollout is best on both metrics: deleting its top patches destroys the prediction about twice as fast as random deletion.

\* Grad-CAM's numbers are approximate: most of its patches are tied at exactly 0, so they depend on how ties are sorted (see Finding 1).

![curves](outputs/faithfulness_curves.png)

**2. Sanity check by model randomization (Adebayo et al. 2018).** I re-initialise the weights from the classifier head downward and measure the rank correlation with the original map. A map that depends on learned weights must change.
- **Attention Rollout stays at 1.00 after the head is randomized.** It cannot depend on the class, which partly fails the test.
- Grad-CAM drops to ~0 immediately. Gradient-weighted rollout decays steadily (0.74 → 0.03). Both pass.

![sanity](outputs/sanity_randomization.png)

**3. Class sensitivity** (top figure). On the cat-and-dog image, the rollout map is *identical* for "tiger cat" and "bull mastiff" (Spearman 1.00). Grad-CAM (−0.43) and gradient-weighted rollout (0.62) move to the correct animal. Gradient-weighted rollout's correlation is still positive because both of its maps share the same background hotspots (Finding 2).

**4. Code-level checks** (`python test_checks.py`). The explicit attention path matches the fused kernel (max logit difference about 2e-6 on my laptop; the exact value depends on the CPU). The hooked maps are valid softmax rows (12 × 12 × 197 × 197). Final-block patch-token gradients are exactly zero, which confirms the Grad-CAM layer choice above.

**Speed** (my laptop: AMD Ryzen 7 5800H, 8 cores / 16 threads, 16 GB RAM, Windows 11, PyTorch 2.15 CPU build using 8 threads; the laptop's RTX 3050 GPU is not used): forward pass 171 ms, forward + backward 536 ms (median of 5 runs). The method maths itself costs < 5 ms.

## Findings and limitations

1. **Grad-CAM is class-sensitive but noisy, and its deletion score is unstable.** It uses only one layer, and its ReLU sets many patches to exactly 0: 140 of 196 on `horses.jpg` (predicted "worm fence"), 138 on `rocket.png` and 126 on `both.png`. The deletion/insertion test then has to order those tied patches arbitrarily. On `horses.jpg`, keeping the same map and only changing the order of the tied patches moves the deletion AUC from 0.51 to 0.69. An earlier run on a different machine gave 0.85, and mine gives 0.44. So I treat Grad-CAM's AUCs as approximate. Both rollout maps have no ties (all 196 values are different on every test image), and their numbers were identical across both machines. A fix would be to break ties randomly and average over several orders.
2. **Background hotspots come from "artifact tokens"** (`python artifact_tokens.py`). In every image tested, 5 plain background patches have about **13–17× the median token norm**. On the coffee and cat images they take **36–40% of `[CLS]` attention in the last layer while being only 2.6% of the patches**, and gradient-weighted rollout ranks all of them in its top 15. On the rocket image they take only 10%, and the method ignores them. This matches Darcet et al. 2023, *"Vision Transformers Need Registers"*: the ViT uses empty patches as scratch memory. Masking these tokens, or using a ViT trained with register tokens, would give cleaner maps.

   ![artifacts](outputs/artifact_tokens.png)
3. **Limits of the evaluation.** There are only 7 images. Gray/blur replacement creates out-of-distribution inputs. Resolution is limited to 16-px patches. With more time I would evaluate on 500+ ImageNet-val images and add a pointing-game score against bounding boxes.

*Test images: `both.png`, `dogs.png`, `horses.jpg` come from the pytorch-grad-cam repo (MIT; images only, no code used). The others are scikit-image sample data.*
