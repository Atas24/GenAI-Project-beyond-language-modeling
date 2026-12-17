"""
train_toy.py
============
A laptop-scale experiment that exercises every part of unified_model.py and
compares the three FFN designs the paper compares (shared, modality-specific,
MoE) at equal active compute per token.

    python src/train_toy.py            # ~3-5 minutes on a 2-core CPU
    python src/train_toy.py --quick    # ~30 seconds, 1 seed, fewer steps

Writes results/toy_results.json (read by make_figures.py).

The data is SYNTHETIC. It is built so that both objectives are non-trivial and
so that text-to-image generation can be scored exactly:

  * text-only sequences  : samples from a fixed random Markov chain
  * "captions"           : 2 class words (identify one of 8 classes) + 2 filler words
  * "images"             : 4 latent patches of 16 dims = class prototype + noise
  * T2I sequences        : <BOS> caption <BOI> image <EOI>
  * I2T sequences        : <BOS> <BOI> image <EOI> caption
  * batch mix            : 50% text-only, 25% T2I, 25% I2T

Nothing here says anything about the paper's absolute numbers. It checks that
the mechanics work and shows the *kind* of analysis the paper runs.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch

from unified_model import BOI, BOS, EOI, Config, MoEFFN, UnifiedModel, generate, training_losses

K_CLASSES, N_PATCH, D_LATENT = 8, 4, 16
CLASS_W0, FILLER0, MARKOV0, VOCAB = 3, 19, 27, 59   # vocabulary layout
SEQ_LEN = 11


class ToyWorld:
    """Fixed synthetic 'world' shared by every run (seeded separately from models)."""

    def __init__(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.proto = torch.randn(K_CLASSES, N_PATCH, D_LATENT, generator=g)
        n = VOCAB - MARKOV0
        logits = torch.randn(n, n, generator=g) * 2.5          # peaked transition matrix
        self.trans = torch.softmax(logits, -1)
        # Entropy rate of the chain = best possible LM loss on text-only data.
        pi = torch.linalg.matrix_power(self.trans, 200)[0]
        self.markov_entropy = float(-(pi[:, None] * self.trans * self.trans.log()).sum())

    def batch(self, n: int, g: torch.Generator):
        n_txt, n_t2i = n // 2, n // 4
        n_i2t = n - n_txt - n_t2i
        tok = torch.zeros(n, SEQ_LEN, dtype=torch.long)
        lat = torch.zeros(n, SEQ_LEN, D_LATENT)
        img = torch.zeros(n, SEQ_LEN, dtype=torch.bool)
        tok[:, 0] = BOS
        # --- text-only: Markov chain ------------------------------------- #
        s = torch.randint(0, VOCAB - MARKOV0, (n_txt,), generator=g)
        for i in range(1, SEQ_LEN):
            tok[:n_txt, i] = s + MARKOV0
            s = torch.multinomial(self.trans[s], 1, generator=g)[:, 0]
        # --- paired data --------------------------------------------------- #
        m = n_t2i + n_i2t
        cls = torch.randint(0, K_CLASSES, (m,), generator=g)
        cap = torch.stack(
            [CLASS_W0 + 2 * cls, CLASS_W0 + 2 * cls + 1,
             FILLER0 + torch.randint(0, 8, (m,), generator=g),
             FILLER0 + torch.randint(0, 8, (m,), generator=g)], 1)
        image = self.proto[cls] + 0.1 * torch.randn(m, N_PATCH, D_LATENT, generator=g)
        a, b = slice(n_txt, n_txt + n_t2i), slice(n_txt + n_t2i, n)
        # T2I: BOS c c f f BOI p p p p EOI
        tok[a, 1:5], tok[a, 5], tok[a, 10] = cap[:n_t2i], BOI, EOI
        lat[a, 6:10], img[a, 6:10] = image[:n_t2i], True
        # I2T: BOS BOI p p p p EOI c c f f
        tok[b, 1], tok[b, 6], tok[b, 7:11] = BOI, EOI, cap[n_t2i:]
        lat[b, 2:6], img[b, 2:6] = image[n_t2i:], True
        return tok, lat, img, cls


@torch.no_grad()
def evaluate(model, world, g, n_batches=8, n_gen=64):
    model.eval()
    for blk in model.blocks:
        if isinstance(blk.ffn, MoEFFN):
            blk.ffn.track = True
            blk.ffn.count_text.zero_(); blk.ffn.count_img.zero_()
    lm = flow = 0.0
    for _ in range(n_batches):
        tok, lat, img, _ = world.batch(256, g)
        _, parts = training_losses(model, tok, lat, img)
        lm += parts["lm"] / n_batches
        flow += parts["flow"] / n_batches
    for blk in model.blocks:
        if isinstance(blk.ffn, MoEFFN):
            blk.ffn.track = False
    # Text-to-image check: caption -> 25-step Euler sample -> nearest prototype.
    hits, mse = 0, 0.0
    for i in range(n_gen):
        c = i % K_CLASSES
        prompt = torch.tensor([BOS, CLASS_W0 + 2 * c, CLASS_W0 + 2 * c + 1, FILLER0, FILLER0 + 1, BOI])
        _, is_img, lat = generate(model, prompt, N_PATCH)
        sample = lat[is_img]
        d = ((world.proto - sample[None]) ** 2).mean((1, 2))
        hits += int(d.argmin() == c)
        mse += float(d[c]) / n_gen
    model.train()
    return {"lm": lm, "flow": flow, "t2i_acc": hits / n_gen, "t2i_mse": mse}


def run(ffn: str, seed: int, steps: int, world: ToyWorld):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    model = UnifiedModel(Config(ffn=ffn))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.05)
    curve = []
    for step in range(steps):
        tok, lat, img, _ = world.batch(96, g)
        loss, parts = training_losses(model, tok, lat, img)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 50 == 0:
            curve.append({"step": step, **parts})
    out = evaluate(model, world, torch.Generator().manual_seed(999))   # same held-out batches for every run
    out["curve"] = curve
    out["params_total"] = sum(p.numel() for p in model.parameters())
    if ffn == "moe":
        out["specialization"] = [blk.ffn.specialization_scores().tolist() for blk in model.blocks]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    if args.quick:
        args.steps, args.seeds = 400, 1
    torch.set_num_threads(2)
    world = ToyWorld()
    results = {"markov_entropy": world.markov_entropy, "steps": args.steps, "runs": {}}
    print(f"Best possible LM loss on text-only data (chain entropy): {world.markov_entropy:.3f} nats\n")
    print(f"{'ffn':<10}{'seed':>5}{'LM loss':>10}{'flow loss':>11}{'T2I acc':>9}{'T2I mse':>9}{'params':>9}{'sec':>6}")
    for ffn in ["shared", "modality", "moe"]:
        results["runs"][ffn] = []
        for seed in range(args.seeds):
            t0 = time.time()
            r = run(ffn, seed, args.steps, world)
            results["runs"][ffn].append(r)
            print(f"{ffn:<10}{seed:>5}{r['lm']:>10.4f}{r['flow']:>11.4f}{r['t2i_acc']:>9.2f}"
                  f"{r['t2i_mse']:>9.4f}{r['params_total']:>9}{time.time() - t0:>6.0f}")
    out = pathlib.Path(__file__).resolve().parent.parent / "results" / "toy_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out}")
