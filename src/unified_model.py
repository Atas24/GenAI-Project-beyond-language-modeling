"""
unified_model.py
================
A small, readable PyTorch implementation of the core training step in

    Tong, Fan, Nguyen et al., "Beyond Language Modeling: An Exploration of
    Multimodal Pretraining", ICML 2026 (arXiv:2603.03276).

It is NOT the authors' code and it is NOT a faithful-scale reproduction. It is
a teaching implementation: every piece the paper describes in Sections 2, 6 and
Appendix C is here in a form you can read in one sitting and run on a laptop CPU.

What is implemented (paper section in brackets):

  1. One decoder-only transformer over a mixed sequence of text tokens and
     continuous visual latents ....................................... [2.2]
  2. The hybrid attention mask: causal for text, bidirectional inside an
     image, causal across images ............................. [2.1, App. C]
  3. Two losses in one forward pass: next-token cross-entropy on text and
     flow matching on visual latents, L = 1.0*L_LM + 3.0*L_flow ....... [2.1]
  4. Three ways to give each modality its own feed-forward capacity:
       - "shared"    one FFN for every token (Transfusion-style baseline)
       - "modality"  one FFN for text, one for vision, hard switch ...... [App. D]
       - "moe"       Mixture-of-Experts with a learned top-k router ..... [6.1]
  5. Modal-switching inference: generate text autoregressively, and when the
     sequence reaches <BOI>, denoise an image with a 25-step Euler sampler,
     then continue .................................................. [App. C]

Conventions (same as the paper):
    z_t = (1 - t) * eps + t * z_0        t=0 is pure noise, t=1 is clean data
    target velocity v = z_0 - eps
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Special text tokens. <BOI>/<EOI> bracket every image, as in Appendix C.
BOS, BOI, EOI = 0, 1, 2


# --------------------------------------------------------------------------- #
# 1. The hybrid attention mask
# --------------------------------------------------------------------------- #
def hybrid_attention_mask(is_img: torch.Tensor) -> torch.Tensor:
    """Build the paper's hybrid mask from a (B, T) boolean "is this an image
    patch" tensor.

    Rule (Section 2.1): text is causal; patches of the same image see each
    other in both directions; nothing sees the future.

    Trick: give every position a *block id*. Each text token is its own block.
    All patches of one image share a block. Then

        position i may attend to position j   <=>   block[j] <= block[i]

    A text token only has itself in its block, so this reduces to the ordinary
    causal mask. An image patch has its whole image in its block, so it sees
    every patch of that image (bidirectional) plus everything earlier.

    Returns a (B, T, T) boolean tensor, True = attention allowed.
    """
    prev_is_img = F.pad(is_img[:, :-1], (1, 0), value=False)
    # A new block starts at every position except "image patch that follows
    # an image patch" (that one continues the current image).
    starts_block = ~(is_img & prev_is_img)
    block = torch.cumsum(starts_block.long(), dim=1)          # (B, T)
    return block[:, None, :] <= block[:, :, None]             # (B, T, T)


# --------------------------------------------------------------------------- #
# 2. Feed-forward variants
# --------------------------------------------------------------------------- #
class SharedFFN(nn.Module):
    """Baseline: every token, text or vision, goes through the same MLP."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x, is_img):
        return self.net(x), x.new_zeros(())


class ModalitySpecificFFN(nn.Module):
    """Two MLPs, one per modality (Appendix D).

    Parameter count doubles, but only ONE of the two runs for any given token,
    so FLOPs per token are identical to SharedFFN. For clarity this toy version
    evaluates both and selects; a real implementation indexes tokens instead.
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.vision = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x, is_img):
        return torch.where(is_img[..., None], self.vision(x), self.text(x)), x.new_zeros(())


class MoEFFN(nn.Module):
    """Mixture-of-Experts FFN with a learned router (Section 6.1).

    Instead of hard-coding "text FFN" and "vision FFN", keep `n_experts` small
    MLPs and let a linear router pick the `top_k` best ones for each token.

    The paper's granularity knob is G = 4 * d_model / d_expert. At fixed
    *active* compute, top_k = G: more granularity means more, smaller experts
    per token. Here d_expert = d_ff / top_k, so the active hidden width
    (top_k * d_expert) equals the dense FFN's d_ff.

    The router is free to send text and vision to the same experts. Whether it
    does is an empirical question, measured by `specialization_scores`.
    """

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 16, top_k: int = 4):
        super().__init__()
        assert d_ff % top_k == 0
        self.n_experts, self.top_k = n_experts, top_k
        d_exp = d_ff // top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.w_in = nn.Parameter(torch.randn(n_experts, d_model, d_exp) / math.sqrt(d_model))
        self.b_in = nn.Parameter(torch.zeros(n_experts, d_exp))
        self.w_out = nn.Parameter(torch.randn(n_experts, d_exp, d_model) / math.sqrt(d_exp))
        # Routing counts per expert, split by modality, for the analysis.
        self.register_buffer("count_text", torch.zeros(n_experts))
        self.register_buffer("count_img", torch.zeros(n_experts))
        self.track = False

    def forward(self, x, is_img):
        probs = F.softmax(self.router(x), dim=-1)                 # (B, T, E)
        top_p, top_i = probs.topk(self.top_k, dim=-1)             # (B, T, k)
        gate = torch.zeros_like(probs).scatter(-1, top_i, top_p)  # zero for unselected experts
        gate = gate / gate.sum(-1, keepdim=True)                  # renormalise over the chosen k

        # Toy-sized shortcut: run every expert densely, then gate. A production
        # MoE only runs the selected experts; the maths is the same.
        h = F.gelu(torch.einsum("btd,edh->bteh", x, self.w_in) + self.b_in)
        y = torch.einsum("bteh,ehd->bted", h, self.w_out)
        out = (gate[..., None] * y).sum(2)

        # Load-balancing loss (Switch-Transformer form): n_experts * sum_e f_e * P_e,
        # f_e = share of routing slots that went to expert e, P_e = mean router prob.
        chosen = (gate > 0).float()
        f = chosen.sum((0, 1)) / chosen.sum()
        balance = self.n_experts * (f * probs.mean((0, 1))).sum()

        if self.track:
            self.count_text += chosen[~is_img].sum(0)
            self.count_img += chosen[is_img].sum(0)
        return out, balance

    def specialization_scores(self) -> torch.Tensor:
        """Appendix F.7: S_i = (R_text - R_image) / (R_text + R_image), where
        R_m is how often expert i is selected for modality-m tokens.
        S > 0.5 -> text expert, S < -0.5 -> vision expert, else multimodal."""
        r_text = self.count_text / self.count_text.sum().clamp(min=1)
        r_img = self.count_img / self.count_img.sum().clamp(min=1)
        return (r_text - r_img) / (r_text + r_img).clamp(min=1e-9)


FFN_TYPES = {"shared": SharedFFN, "modality": ModalitySpecificFFN, "moe": MoEFFN}


# --------------------------------------------------------------------------- #
# 3. Transformer block and full model
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    """Pre-norm decoder block. Self-attention is SHARED across modalities in
    all three variants; only the FFN differs."""

    def __init__(self, d_model, n_heads, d_ff, ffn, **ffn_kw):
        super().__init__()
        self.n_heads = n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ffn = FFN_TYPES[ffn](d_model, d_ff, **ffn_kw)

    def forward(self, x, mask, is_img):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])   # hybrid mask goes here
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        y, aux = self.ffn(self.ln2(x), is_img)
        return x + y, aux


@dataclass
class Config:
    vocab: int = 59          # text vocabulary size (incl. BOS/BOI/EOI)
    d_latent: int = 16       # size of one visual latent "patch"
    d_model: int = 48
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 64           # active FFN hidden width per token
    ffn: str = "moe"         # "shared" | "modality" | "moe"
    n_experts: int = 16
    top_k: int = 4
    max_len: int = 32
    lambda_lm: float = 1.0   # paper defaults (Section 2.1)
    lambda_flow: float = 3.0
    lambda_balance: float = 0.01


class UnifiedModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        kw = dict(n_experts=cfg.n_experts, top_k=cfg.top_k) if cfg.ffn == "moe" else {}
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        # The paper replaces Transfusion's U-Net with plain linear projections.
        self.vis_in = nn.Linear(cfg.d_latent, cfg.d_model)
        self.vis_out = nn.Linear(cfg.d_model, cfg.d_latent)       # flow-matching head
        self.t_emb = nn.Sequential(nn.Linear(1, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.blocks = nn.ModuleList(
            [Block(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.ffn, **kw) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab)          # vocabulary head

    def forward(self, tokens, latents, is_img, t):
        """tokens  (B,T)   token ids (ignored at image positions)
        latents (B,T,d) noisy visual latents z_t (ignored at text positions)
        is_img  (B,T)   True at image-patch positions
        t       (B,T)   flow time of each patch (ignored at text positions)
        Returns text logits (B,T,V), predicted velocity (B,T,d), aux loss."""
        T = tokens.shape[1]
        x_text = self.tok_emb(tokens)
        x_img = self.vis_in(latents) + self.t_emb(t[..., None])
        x = torch.where(is_img[..., None], x_img, x_text) + self.pos_emb(torch.arange(T, device=tokens.device))
        mask = hybrid_attention_mask(is_img)
        aux = x.new_zeros(())
        for blk in self.blocks:
            x, a = blk(x, mask, is_img)
            aux = aux + a
        x = self.ln_f(x)
        return self.lm_head(x), self.vis_out(x), aux


# --------------------------------------------------------------------------- #
# 4. The core training step
# --------------------------------------------------------------------------- #
def training_losses(model: UnifiedModel, tokens, clean_latents, is_img):
    """One joint forward pass, two losses (Section 2.1 / Appendix C).

    tokens (B,T), clean_latents (B,T,d) = z_0, is_img (B,T).
    Assumes each sequence holds at most one image (one flow time per sequence);
    for video the paper samples an independent t per frame.
    """
    B, T = tokens.shape
    # --- flow matching: corrupt the image -------------------------------- #
    t = torch.rand(B, 1, device=tokens.device).expand(B, T)      # t ~ U[0,1]
    eps = torch.randn_like(clean_latents)
    z_t = (1 - t[..., None]) * eps + t[..., None] * clean_latents
    v_target = clean_latents - eps

    logits, v_pred, aux = model(tokens, z_t, is_img, t)

    # --- L_flow: MSE on velocity, image positions only -------------------- #
    flow = ((v_pred - v_target) ** 2).mean(-1)
    loss_flow = (flow * is_img).sum() / is_img.sum().clamp(min=1)

    # --- L_LM: next-token CE where both the input and the target are text - #
    predict_here = ~is_img[:, :-1] & ~is_img[:, 1:]
    ce = F.cross_entropy(logits[:, :-1].transpose(1, 2), tokens[:, 1:], reduction="none")
    loss_lm = (ce * predict_here).sum() / predict_here.sum().clamp(min=1)

    cfg = model.cfg
    total = cfg.lambda_lm * loss_lm + cfg.lambda_flow * loss_flow + cfg.lambda_balance * aux
    return total, {"lm": loss_lm.item(), "flow": loss_flow.item()}


# --------------------------------------------------------------------------- #
# 5. Modal-switching inference
# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate(model: UnifiedModel, prompt: torch.Tensor, n_patches: int, max_new: int = 16, steps: int = 25):
    """Appendix C: decode text token by token; on <BOI> switch to diffusion.

    prompt: (T0,) text token ids. Returns (tokens, is_img, latents) for the
    whole sequence. Greedy text decoding; no classifier-free guidance (the
    paper uses CFG = 3.0, left out here to keep the loop short).
    """
    d = model.cfg.d_latent
    tokens = prompt.clone()[None]
    is_img = torch.zeros_like(tokens, dtype=torch.bool)
    lat = torch.zeros(1, tokens.shape[1], d)
    tt = torch.ones(1, tokens.shape[1])           # finished images sit at t = 1 (clean)

    def step_text():
        logits, _, _ = model(tokens, lat, is_img, tt)
        return logits[0, -1].argmax()

    for _ in range(max_new):
        if tokens[0, -1] == BOI:
            # ---- switch to continuous mode: append noise, denoise in place -
            z = torch.randn(1, n_patches, d)
            pad_tok = torch.zeros(1, n_patches, dtype=torch.long)
            tokens = torch.cat([tokens, pad_tok], 1)
            is_img = torch.cat([is_img, torch.ones(1, n_patches, dtype=torch.bool)], 1)
            lat = torch.cat([lat, z], 1)
            tt = torch.cat([tt, torch.zeros(1, n_patches)], 1)
            for i in range(steps):                               # Euler: z <- z + v * dt
                tt[:, -n_patches:] = i / steps
                _, v, _ = model(tokens, lat, is_img, tt)
                lat[:, -n_patches:] += v[:, -n_patches:] / steps
            tt[:, -n_patches:] = 1.0
            nxt = torch.tensor(EOI)                              # close the image, back to text
        else:
            nxt = step_text()
        tokens = torch.cat([tokens, nxt.view(1, 1)], 1)
        is_img = torch.cat([is_img, torch.zeros(1, 1, dtype=torch.bool)], 1)
        lat = torch.cat([lat, torch.zeros(1, 1, d)], 1)
        tt = torch.cat([tt, torch.ones(1, 1)], 1)
        if tokens.shape[1] >= model.cfg.max_len or nxt == EOI:
            break
    return tokens[0], is_img[0], lat[0]


if __name__ == "__main__":
    # Smoke test: print the hybrid mask for  [t t <BOI> p p p <EOI> t]
    layout = torch.tensor([[0, 0, 0, 1, 1, 1, 0, 0]], dtype=torch.bool)
    names = ["t", "t", "BOI", "p", "p", "p", "EOI", "t"]
    m = hybrid_attention_mask(layout)[0]
    print("rows = query position, columns = what it may attend to\n")
    print("      " + " ".join(f"{n:>3}" for n in names))
    for n, row in zip(names, m):
        print(f"{n:>4}  " + " ".join("  x" if a else "  ." for a in row))
