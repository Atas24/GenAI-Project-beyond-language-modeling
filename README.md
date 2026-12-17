# Beyond Language Modeling: one transformer for text and vision, trained from scratch

A standalone guide to **Tong, Fan, Nguyen et al., "Beyond Language Modeling: An Exploration of Multimodal Pretraining" (ICML 2026)**, built as the final project for DS 6340 Gen AI Models in Theory and Practice (Vanderbilt, Fall 2026).

| | |
|---|---|
| **Presentation video** | [Watch on Google Drive](https://drive.google.com/file/d/1pjR17tcvsrWYDC8j4fscDCiLk04Lwo7j/view?usp=sharing) |
| **Interactive page** | `TODO: https://<your-username>.github.io/<repo-name>/` (source: [`docs/index.html`](docs/index.html), also opens straight from disk) |
| **Paper** | [arXiv:2603.03276](https://arxiv.org/abs/2603.03276) · [PMLR v306](https://proceedings.mlr.press/v306/tong26c.html) |
| **Code** | [`src/`](src/) — runs on a laptop CPU in a few minutes |

Read this file top to bottom. Sections 1 to 5 follow the order of the talk: problem, method, results, critique, discussion question. Sections 6 to 9 cover running the code, the repository layout, references, and credits.

---

## 1. The problem

Large language models learn from text, and text is a human summary of the world rather than the world itself. The authors give two reasons to go beyond it: high-quality text is running out, and images and video carry information about how things look and move that text leaves out.

The natural answer is a single model trained on all of it. Before this paper, three things made that hard to study:

1. **Confounded starting points.** Most "unified" multimodal models are built on top of a pretrained LLM. When such a model does something well, you cannot tell whether joint training taught it or the LLM already knew it.
2. **Two visual representations.** Systems such as Janus and BAGEL encode an image one way to understand it (a semantic encoder such as SigLIP) and another way to generate it (a VAE). That doubles the machinery and the cost.
3. **Modality competition.** The common belief was that adding vision makes the language side worse, a "modality tax" for sharing weights.

**What the paper contributes.** It trains one decoder-only transformer *from scratch* on text, video, image-text pairs and action-conditioned video, changes one design factor at a time under a fixed compute budget, and reports what each factor does. It is a controlled study of the design space, not a new state-of-the-art model.

| Axis studied | Question | Finding |
|---|---|---|
| Visual representation (Sec. 3) | Is a VAE needed for generation? | No. A single semantic encoder (SigLIP 2, used as a Representation Autoencoder, "RAE") is best at both understanding and generation. |
| Data (Sec. 4) | Does vision data hurt language? | Raw video does not. The small text penalty comes from image *captions* being a different kind of text. Modalities help each other. |
| World modeling (Sec. 5) | Does it need special data or architecture? | Mostly not. Navigation planning quality saturates with 1% in-domain data. |
| Architecture (Sec. 6) | How should capacity be divided between modalities? | Let a Mixture-of-Experts (MoE) router learn the split. |
| Scaling (Sec. 7) | Do both modalities scale the same way? | No. Vision wants more data per parameter than language. MoE narrows the gap. |

**How this connects to the course.** Everything here is a modification of the decoder-only transformer: the attention mask, the feed-forward block, the output head and the loss. Nothing else changes.

---

## 2. How it works

### 2.1 Architecture

```mermaid
flowchart BT
    T["Text<br/>BPE tokens → embedding"] --> X
    I["Image or video frame<br/>frozen SigLIP 2 → 256 latents<br/>+ noise at level t"] --> P["linear projection"] --> X
    X["one mixed sequence<br/>&lt;BOI&gt; ... &lt;EOI&gt; around each image"] --> A
    subgraph BLOCK["decoder block × L"]
      A["shared self-attention<br/>hybrid mask"] --> F["feed-forward<br/>router picks top-k experts per token"]
    end
    F --> H1["vocabulary head<br/>next-token cross-entropy"]
    F --> H2["linear flow head<br/>flow matching (velocity)"]
```

Four changes relative to a text-only GPT-style model:

1. **Images enter as continuous vectors.** A frozen visual encoder turns a 224×224 image into 256 latent vectors. A linear layer projects them to the model width. There is no discrete image tokenizer and, unlike Transfusion, no U-Net.
2. **A hybrid attention mask.** Text stays causal. The patches of one image attend to each other in both directions. Nothing attends to the future.
3. **Modality-aware feed-forward layers.** Self-attention is shared. The FFN is not: either one FFN per modality, or (the final design) many small experts with a learned router.
4. **Two losses, one forward pass.** Cross-entropy at text positions, flow matching at image positions.

Default model: 2.3B parameters, 1.5B active per token. MoE studies: 13.5B total, 1.5B active.

### 2.2 The two objectives

Text: standard next-token cross-entropy, `L_LM`.

Images: flow matching. For clean latents `z0`, noise `ε ~ N(0, I)` and a time `t ~ U[0, 1]`:

```
z_t    = (1 − t)·ε + t·z0                    # t = 0 is pure noise, t = 1 is the clean image
L_flow = E ‖ v_θ(z_t, t) − (z0 − ε) ‖²        # predict the velocity from noise to data
L      = 1.0·L_LM + 3.0·L_flow
```

Generation runs the other way: start from noise and take 25 Euler steps `z ← z + v_θ(z, t)/25`. The paper adds classifier-free guidance at scale 3.0.

### 2.3 The hybrid mask

Give every position a *block id*: each text token is its own block, and all patches of one image share a block. Then position `i` may attend to position `j` exactly when `block[j] ≤ block[i]`.

```
query ↓  may attend to →     t   t  BOI  p   p   p  EOI  t
                       t     x   .   .   .   .   .   .   .
                       t     x   x   .   .   .   .   .   .
                     BOI     x   x   x   .   .   .   .   .
                       p     x   x   x   x   x   x   .   .     ← a patch sees later patches
                       p     x   x   x   x   x   x   .   .       of its own image
                       p     x   x   x   x   x   x   .   .
                     EOI     x   x   x   x   x   x   x   .
                       t     x   x   x   x   x   x   x   x
```

Why: a diffusion model denoises all patches of an image jointly, so they need to see each other. Text must not see ahead or next-token prediction is trivial. (`python src/unified_model.py` prints this table. The [interactive page](docs/index.html#mask) lets you build your own sequence.)

### 2.4 Mixture-of-Experts feed-forward

Replace the block's single FFN with `E` small FFNs ("experts") and a linear router. For each token the router scores all experts and the top `k` run.

- **Granularity** `G = 4·d_model / d_expert`. At fixed compute per token, `k = G`: higher granularity means more, smaller experts per token. The paper sweeps G ∈ {1, 4, 16, 32, 64}. Vision stops improving at G = 4, language at G = 16, and nothing improves past 32. The paper uses G = 16 (512-wide experts, 16 active out of 256).
- **Sparsity.** Holding 16 active experts fixed and growing the pool from 32 to 1008 improves both modalities at the same FLOPs.
- **Shared experts.** One always-on expert *per modality* beats one global shared expert and beats none (Table 1).

Nobody tells the router which experts are for text. Whether it separates the modalities is measured afterwards with a specialization score per expert, `S = (R_text − R_image) / (R_text + R_image)`, where `R_m` is how often the expert is chosen for tokens of modality `m`. `S > 0.5` is a text expert, `S < −0.5` a vision expert, otherwise multimodal.

### 2.5 Pseudocode

```
Algorithm 1  Unified training step
Input: sequence s of text tokens and clean image latents z0, each image wrapped in <BOI> ... <EOI>
       is_img[i] = True where position i is an image patch

 1  for each image frame f in s:                        # corrupt images, leave text alone
 2      t_f ~ Uniform(0, 1);  eps ~ Normal(0, I)
 3      z_t[f]    = (1 − t_f)·eps + t_f·z0[f]
 4      target[f] = z0[f] − eps
 5  x[i] = Embed(s[i])                        if not is_img[i]
 6  x[i] = Linear_in(z_t[i]) + TimeEmb(t)     if is_img[i]
 7  block[i]   = index of the text token or image that position i belongs to
 8  mask[i][j] = (block[j] <= block[i])
 9  for each layer:
10      x = x + SelfAttention(x, mask)                  # shared across modalities
11      for each position i:                            # MoE feed-forward
12          p = softmax(Router(x[i]));  K = indices of the top-k entries of p
13          x[i] = x[i] + Σ_{e in K} (p[e] / Σ_{K} p) · Expert_e(x[i])
14  L_LM   = cross_entropy(VocabHead(x[i]), s[i+1])     over text positions
15  L_flow = mean ‖Linear_out(x[i]) − target[i]‖²       over image positions
16  return 1.0·L_LM + 3.0·L_flow
```

```
Algorithm 2  Modal-switching generation
 1  repeat:
 2      next = sample from VocabHead(model(sequence))           # ordinary autoregressive text
 3      append next
 4      if next == <BOI>:
 5          z = Normal(0, I) of shape (n_patches, d);  append z as image positions
 6          for step = 0 .. 24:                                  # Euler sampler
 7              v = flow head output at the image positions, with t = step/25
 8              z = z + v / 25
 9          append <EOI>                                         # then continue with text
```

Each line maps to code in [`src/unified_model.py`](src/unified_model.py):

| Pseudocode | Function |
|---|---|
| Alg. 1, lines 7–8 | `hybrid_attention_mask` |
| Alg. 1, lines 11–13 | `MoEFFN.forward` (and `SharedFFN`, `ModalitySpecificFFN` for the baselines) |
| Alg. 1, lines 1–6, 14–16 | `training_losses` |
| Alg. 2 | `generate` |
| Specialization score | `MoEFFN.specialization_scores` |

---

## 3. Results and evaluation

### 3.1 How the paper evaluates

Every comparison fixes the compute budget and hyperparameters and changes one thing. Models are evaluated at the end of pretraining.

| Capability | Metric | Direction |
|---|---|---|
| Language | Perplexity on held-out DCLM web text, and on an in-house "Notes" corpus (out of distribution) | lower |
| Image generation | DPG-Bench and GenEval (prompt alignment), COCO FID, diffusion loss on CC12M | higher, higher, lower, lower |
| Visual understanding | Mean accuracy on 16 VQA benchmarks (the Cambrian suite) after 1 epoch of finetuning | higher |
| World modeling | Zero-shot navigation planning with CEM; absolute trajectory error (ATE), relative pose error (RPE) | lower |
| Scaling | IsoFLOP sweeps: validation loss vs. model size at fixed compute | fitted exponents |

### 3.2 The headline results

**Stacking the design choices (Sec. 6.3).** Same data, hyperparameters and FLOPs in every row.

![Stacking design choices](figures/fig1_stacking.png)

| Configuration | DCLM perplexity ↓ | DPG ↑ |
|---|---:|---:|
| Shared FFN, SD-VAE (Transfusion-style baseline) | 15.93 | 0.45 |
| + modality-specific FFN | 15.13 | 0.47 |
| + SigLIP 2 encoder instead of VAE | 15.06 | 0.57 |
| + MoE instead of dense | 12.49 | 0.63 |
| + x-prediction instead of velocity prediction | not stated | 0.65 |

What this means: the encoder swap is the largest single gain for images, and it costs language nothing. MoE is the largest gain for language and also helps images. A dual-encoder setup (SigLIP 2 to understand, SD-VAE to generate) was worse than SigLIP 2 alone on both metrics, and Mixture-of-Transformers, which separates the modalities by hand, was worse than MoE.

**General data beats more task data (Figs. 7, 8).**

![Synergy](figures/fig2_synergy.png)

- VQA: 20B VQA tokens plus 80B of *any* other data (video 36.1, image-text 36.9, text 37.9) beats 100B VQA tokens alone (35.7).
- Navigation: 50B navigation tokens plus 50B of plain video (ATE 1.410) beats 100B navigation tokens (1.669). With a 200B budget, performance saturates when only 1% is navigation data.
- Actions are written as ordinary text, for example `action: dx=+1.338, dy=-0.659, dyaw=-0.707`, with no action-specific module. The model also follows free-form commands it was not trained on, such as "get out of the shadow!" (qualitative examples only).

**Does vision hurt language? (Figs. 3, 5; Table 3).** Text + video matches or beats text-only perplexity. Text + image-text pairs is the worst mix for perplexity. The paper traces this to the captions: the farther a caption source is from web text in embedding space, the more perplexity suffers.

| Caption source | Cosine distance to DCLM text |
|---|---:|
| MetaCLIP (web alt-text) | 0.196 |
| Shutterstock | 0.215 |
| MetaCLIP recaptioned by a VLM | 0.286 |

**Is there a modality tax at equal compute? (Figs. 11, 13, at 10²¹ FLOPs.)**

| | Unified | Single-modality baseline | |
|---|---:|---:|---|
| Dense: DCLM perplexity ↓ | 13.3 | 13.6 | unified better |
| Dense: DPG ↑ | 0.622 | 0.598 | unified better |
| Dense: COCO FID ↓ | 39.3 | 41.5 | unified better |
| MoE: DCLM perplexity ↓ | 12.3 | 12.0 | unified slightly worse |
| MoE: COCO FID ↓ | 39.2 | 39.8 | unified better |

**What the experts learn (Sec. 6.2).** In a 13.5B MoE trained on 1T tokens, more experts specialize in text than in vision even with load balancing. Early layers are text-heavy; later layers have more vision and multimodal experts. Vision experts do not specialize by diffusion timestep, and the same experts fire for image understanding and image generation (correlation ≥ 0.90 in every layer), which supports the single-representation finding.

### 3.3 Scaling laws, worked through

For compute budget `C`, the best model size and token count follow `N_opt ∝ C^a` and `D_opt ∝ C^b` with `a + b = 1`. Eliminating `C` gives the data a model of size `N` wants: `D_opt ∝ N^(b/a)`.

| | a (parameters) | b (data) | D ∝ N^(b/a) |
|---|---:|---:|---:|
| Dense, language | 0.47 | 0.53 | N^1.13 |
| Dense, vision | 0.37 | 0.63 | N^1.70 |
| MoE, language | 0.41 | 0.59 | N^1.44 |
| MoE, vision | 0.36 | 0.64 | N^1.78 |

Language in a dense model is close to Chinchilla's balanced scaling. Vision is tilted toward data. The ratio of vision data to language data therefore grows with model size, as `N^0.57` for dense models: about 14× by 100B parameters and 51× by 1T (paper, Sec. 7).

![Scaling](figures/fig3_scaling.png)

`python src/scaling_laws.py` reproduces this arithmetic and extends it:

- **Our extension (not in the paper):** applying the same formula to the MoE exponents gives a ratio growing as `N^0.34`, about 4.8× at 100B and 10× at 1T.
- **Where the narrowing comes from:** language's data exponent moves from 0.53 to 0.59. Vision's moves from 0.63 to 0.64. MoE closes the gap by making language more data-hungry, not by making vision less so. Going from 1B to 100B, a dense model wants about 180× more language tokens and 2,500× more vision tokens; an MoE wants about 750× and 3,600×.
- **How much to trust a 0.05 gap:** the script also runs the IsoFLOP fitting procedure on a synthetic loss surface with a known answer. With 0.5% run-to-run noise in the loss, a fitted exponent wobbles by about ±0.01. So the dense gap (0.10) is well clear of that, the MoE gap (0.05) is still several standard deviations, and the 0.01 shift in vision is indistinguishable from noise. This is an illustration on synthetic data; the paper does not report uncertainty for its exponents.

### 3.4 Our toy experiment

To check that the mechanics work end to end, [`src/train_toy.py`](src/train_toy.py) trains the model in `unified_model.py` on synthetic data (Markov-chain "text", 8 classes of caption/"image" pairs with 4 latent patches each), with the paper's loss weights, for three FFN designs at equal active width. 5 seeds each, 2,000 steps, about 50–80k parameters.

![Toy experiment](figures/fig4_toy.png)

| FFN design | Held-out LM loss ↓ | Held-out flow loss ↓ | Caption → image, nearest-prototype accuracy | Total params |
|---|---:|---:|---:|---:|
| Shared | 1.7001 ± 0.0026 | 0.336 ± 0.015 | 100% | 43,115 |
| Modality-specific | **1.6906 ± 0.0010** | 0.323 ± 0.006 | 100% | 55,627 |
| MoE (16 experts, top-4) | 1.6961 ± 0.0026 | 0.321 ± 0.018 | 100% | 81,803 |

(mean ± sample standard deviation over 5 seeds; full numbers in [`results/toy_results.json`](results/toy_results.json))

What it shows, and what it does not:

- Both losses fall in one forward pass (LM 4.25 → 1.70, flow 2.39 → 0.28 for the shared model), and sampling with the modal-switching loop produces the right class of "image" for every caption. The mechanics are correct.
- Modality-specific FFNs give a small, consistent language gain over a shared FFN: every modality-specific seed beats every shared seed. That matches the direction of the paper's result (15.93 → 15.13).
- MoE lands between the two on language. Flow-loss differences are inside seed noise. At this size we do **not** reproduce the paper's MoE advantage, which is unsurprising: the paper's gain appears with 256 experts and trillions of tokens.
- Of 160 experts across all MoE runs, 21 score as text experts, 1 as vision, 138 as multimodal. Some specialization appears without being asked for and it leans toward text, the same direction the paper reports, but most experts stay shared at this scale.

This is a sanity check on synthetic data. It is not evidence for or against the paper's claims at scale.

### 3.5 Interactive component

[`docs/index.html`](docs/index.html) is one self-contained file (no libraries, no network), served by GitHub Pages or opened directly. It has three things to try:

1. **Mask explorer.** Build a sequence of text tokens and images, hover any row, and compare the hybrid mask with a plain causal mask.
2. **MoE explorer.** Move granularity G to see expert size, active count and pool size change at fixed compute. Route tokens through a simulated router and watch the specialization score classify experts as the two modalities become easier or harder to tell apart.
3. **Scaling explorer.** Set the data exponents (paper presets for dense and MoE), scale the model from 1B to 1T, and read off how much language data, vision data and ratio growth that implies.

The page also holds the discussion question with a timer and a reveal button.

---

## 4. Critique, limitations and future work

**What the evidence supports well**

- A single semantic encoder is enough. This is shown across three encoder families and confirmed again inside the MoE analysis.
- Unified training does not have to cost language at this scale. The dense unified model beats the text-only model at equal compute.
- Diverse pretraining data transfers. Two different downstream tasks (VQA, navigation) show the same pattern.

**Where the claims should be read narrowly**

1. **"From scratch" applies to the transformer, not the whole system.** The visual encoder is a frozen SigLIP 2, itself trained on image-text pairs. Some language supervision enters through it. The paper does test encoders trained without language (DINOv2, WebSSL) and raw pixels, and the language-supervised SigLIP 2 still comes out best overall.
2. **The scaling laws are extrapolations.** Fits use compute budgets up to about 10²¹ FLOPs and model sizes up to roughly 10B parameters. The 14× and 51× figures project to 100B and 1T. No confidence intervals are given for the exponents.
3. **MoE "harmonizes" from one side.** As shown in 3.3, the gap narrows because language becomes more data-hungry. The vision data requirement is unchanged or slightly higher.
4. **Equal FLOPs is not equal memory.** The MoE models activate 1.5B parameters per token but store 13.5B. The gain over dense models is real per unit of compute, but the models are nine times larger to hold in memory. The authors also note that uneven token load across experts is a hardware bottleneck.
5. **The modality tax is small, not zero.** Under MoE the unified model is 0.3 perplexity behind text-only (12.3 vs 12.0). Rebalancing the loss toward images ("loss centering", Table 4) raises DPG by 0.042 and perplexity by 0.30, so the two objectives still trade off.
6. **World modeling is shown on one task family.** Navigation on SCAND and RECON with a CEM planner. Language-commanded control is shown with pictures, not numbers.
7. **Absolute quality is modest and the setting is small.** 224×224 images, 256 tokens per image, video at 1 frame per second, average VQA accuracy below 41% after finetuning. The paper does not compare against production systems; it is a study of trends.
8. **Not fully reproducible.** Shutterstock pairs, the "Notes" evaluation corpus and the 12M annotated video clips are in-house, and model weights and code were not part of what we reviewed.

**Limitations the authors state (Appendix A):** no post-training or reinforcement learning, MoE design space not exhausted, interleaved image-text data excluded.

**Limitations of this repository:** our code is a teaching implementation at roughly 10⁻⁵ of the paper's scale on synthetic data. It omits classifier-free guidance, per-frame timesteps for video, x-prediction, the noise-schedule shift, and per-modality shared experts. The MoE projections in 3.3 are our arithmetic on the paper's exponents, not results from the paper.

**Next steps we would want to see**

- Bootstrap or multi-seed uncertainty on the scaling exponents, and one data point above 10B parameters to test the extrapolation.
- A second world-modeling domain (for example manipulation) with quantitative scores for language-conditioned control.
- Higher resolution and frame rate. More tokens per image changes the vision token budget, which may change the scaling exponent itself.
- An encoder trained without language supervision at full scale, to close the "from scratch" gap. The paper's WebSSL and DINOv2 runs are a start.
- Interleaved documents and post-training, as the authors propose.

---

## 5. Discussion question

> MoE cuts the gap between the vision and language data exponents in half, from 0.10 to 0.05. Suppose you are scaling a unified MoE model from 1B to 100B active parameters. Compared with a dense model, do you now need to collect **less vision data**, or **more language data**? What does that tell you about where the "harmony" comes from?

<details>
<summary>Answer (try the scaling explorer first)</summary>

More language data. Vision is not cheaper. From 1B to 100B, a dense model wants about 180× more language tokens and 2,500× more vision tokens. An MoE model wants about 750× and 3,600×. The ratio between them fell from about 14× to about 5×, but both absolute numbers rose.

The harmony comes from sparsity changing how language scales, moving it toward the data-heavy regime vision was already in. One plausible reason (our reading, not tested in the paper): with many experts each token only updates a few, so each expert sees fewer examples and the model needs more text to fill its capacity. This is good for building one model with a single data-to-parameter recipe. It does not reduce the vision data bill.

</details>

---

## 6. Setup and how to run

Requires Python 3.10 or newer. No GPU needed.

```bash
git clone <this-repo-url>
cd <repo-name>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/unified_model.py      # prints the hybrid attention mask               (1 second)
python src/scaling_laws.py       # scaling-law arithmetic and IsoFLOP fitting demo (10 seconds)
python src/train_toy.py --quick  # one seed, 400 steps                            (about 30 seconds)
python src/train_toy.py --seeds 5   # the run reported above                      (about 7 minutes on 2 CPU cores)
python src/make_figures.py       # redraws everything in figures/
```

`train_toy.py` overwrites `results/toy_results.json`; `make_figures.py` reads it. Seeds are fixed, so results should match to within floating-point differences between PyTorch versions (ours: PyTorch 2.15, CPU).

**Interactive page.** Open `docs/index.html` in any browser. To host it: repository Settings → Pages → "Deploy from a branch" → branch `main`, folder `/docs`.

## 7. Repository layout

```
README.md               this file
docs/index.html         interactive page and presentation site (GitHub Pages root)
src/unified_model.py    the model: hybrid mask, three FFN variants, joint loss, modal-switching generation
src/train_toy.py        toy comparison of shared vs. modality-specific vs. MoE feed-forward layers
src/scaling_laws.py     scaling-law arithmetic and an IsoFLOP fitting demo
src/make_figures.py     draws figures/ from the paper's reported numbers and from results/
figures/                fig1–fig4 (PNG)
results/toy_results.json  raw output of the toy run (per-seed losses, loss curves, expert scores)
requirements.txt        torch, numpy, matplotlib
LICENSE                 MIT (our code and text)
```

## 8. References

**The paper**

Tong, S.\*, Fan, D.\*, Nguyen, J.\*, Brown, E., Zhou, G., Qian, S., Zheng, B., Vallaeys, T., Fergus, R., Murray, N., Ghazvininejad, M., Lewis, M., Ballas, N., Bar, A., Rabbat, M., Verbeek, J., Zettlemoyer, L., Sinha, K., LeCun, Y., & Xie, S. (2026). Beyond Language Modeling: An Exploration of Multimodal Pretraining. *Proceedings of the 43rd International Conference on Machine Learning*, PMLR 306. arXiv:2603.03276. https://arxiv.org/abs/2603.03276

**Additional references**

1. Zhou, C., et al. (2025). *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model.* ICLR. arXiv:2408.11039. — The framework this paper starts from. Read it for the original one-model, two-loss idea and the attention mask.
2. Hoffmann, J., et al. (2022). *Training Compute-Optimal Large Language Models* ("Chinchilla"). NeurIPS. arXiv:2203.15556. — Introduces the IsoFLOP method used in Section 7. Needed to interpret the exponents.
3. Lipman, Y., et al. (2023). *Flow Matching for Generative Modeling.* ICLR. arXiv:2210.02747. — The image objective. Explains why the target is a velocity and why a simple Euler sampler works.
4. Zheng, B., Ma, N., Tong, S., & Xie, S. (2026). *Diffusion Transformers with Representation Autoencoders.* ICLR. arXiv:2510.11690. — The RAE idea: diffusing directly in a semantic encoder's latent space. Explains why a single encoder can replace the VAE.
5. Shazeer, N., et al. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR. arXiv:1701.06538. — The original top-k gated MoE layer, useful background for Section 6.
6. Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS. arXiv:1706.03762. — The baseline architecture every change here is measured against.

## 9. License, sources and credits

- **Our code and text:** MIT License, see [`LICENSE`](LICENSE).
- **The paper:** distributed by the authors under CC BY 4.0 (arXiv). We do not reproduce any figure from it. Figures 1 to 3 here are redrawn by `make_figures.py` from numbers printed in the paper's text, tables and figure labels; Figure 4 is our own experiment.
- **No external data or pretrained weights** are used. The toy data is generated by `train_toy.py`.
- **AI assistance:** AI was used throughout this project to assist with project organization, model execution, and video editing. I independently conducted the analysis, developed the presentation, interpreted the model results, and provided the technical explanations, with some assistance from AI in clarifying technical concepts. AI primarily served as a supporting tool to streamline the workflow rather than replace my analytical contributions or understanding of the project.

### Team and contributions

| Member | Contribution |
|---|---|
| `TODO: name` | `TODO: e.g. paper analysis, README sections 1–3, presentation parts 1–2` |
| `TODO: name` | `TODO: e.g. code, toy experiment, interactive page, presentation parts 3–4` |
