"""
scaling_laws.py
===============
Works through the paper's scaling-law argument (Section 7) with nothing but
arithmetic, so the headline claim can be checked by hand.

    python src/scaling_laws.py

Part 1 uses the four exponent pairs the paper reports and derives what they
imply. Part 2 shows the IsoFLOP *method* on a synthetic loss surface where the
right answer is known, so you can see the fitting procedure recover it.

Background. For a compute budget C (FLOPs), the best model size N and token
count D follow power laws

        N_opt ~ C^a        D_opt ~ C^b        a + b = 1   (since C ~ 6*N*D)

Eliminating C gives how much data a model of size N "wants":

        D_opt ~ N^(b/a)
"""
from __future__ import annotations

import numpy as np

# Exponents (a, b) reported in the paper, Figures 10 and 12.
PAPER_EXPONENTS = {
    "dense": {"language": (0.47, 0.53), "vision": (0.37, 0.63)},
    "moe":   {"language": (0.41, 0.59), "vision": (0.36, 0.64)},
}


def data_exponent(a: float, b: float) -> float:
    """D_opt ~ N^(b/a): tokens wanted as a function of model size."""
    return b / a


def vision_to_language_ratio_growth(arch: str, scale_up: float) -> float:
    """How much the ratio (vision tokens wanted / language tokens wanted) grows
    when the model gets `scale_up` times bigger.

        ratio(N) ~ N^(b_v/a_v) / N^(b_l/a_l) = N^gamma,  gamma = b_v/a_v - b_l/a_l
    """
    e = PAPER_EXPONENTS[arch]
    gamma = data_exponent(*e["vision"]) - data_exponent(*e["language"])
    return scale_up ** gamma


def part1():
    print("PART 1 - what the reported exponents imply\n")
    print(f"{'arch':<7}{'modality':<10}{'a (params)':>11}{'b (data)':>10}{'D ~ N^(b/a)':>13}")
    for arch, mods in PAPER_EXPONENTS.items():
        for mod, (a, b) in mods.items():
            print(f"{arch:<7}{mod:<10}{a:>11.2f}{b:>10.2f}{data_exponent(a, b):>13.2f}")
    print()
    for arch in PAPER_EXPONENTS:
        e = PAPER_EXPONENTS[arch]
        gamma = data_exponent(*e["vision"]) - data_exponent(*e["language"])
        gap = e["vision"][1] - e["language"][1]
        print(f"{arch}: exponent gap b_v - b_l = {gap:.2f};  vision/language data ratio ~ N^{gamma:.2f}")
        for s, label in [(100, "1B -> 100B"), (1000, "1B -> 1T  ")]:
            print(f"    {label}: ratio grows {vision_to_language_ratio_growth(arch, s):5.1f}x")
    print(
        "\nThe dense rows reproduce the paper's statement (ratio grows as O(N^0.57): 14x at"
        "\n100B, 51x at 1T; 51x corresponds to the rounded exponent 0.57, the unrounded 0.575"
        "\ngives 53x). The MoE rows are OUR extension of the same arithmetic to the MoE"
        "\nexponents; the paper reports the exponents but not these ratios.\n"
    )
    print("Where does the MoE gap reduction come from?")
    d, m = PAPER_EXPONENTS["dense"], PAPER_EXPONENTS["moe"]
    print(f"    language b: {d['language'][1]:.2f} -> {m['language'][1]:.2f}  (moved {m['language'][1] - d['language'][1]:+.2f})")
    print(f"    vision   b: {d['vision'][1]:.2f} -> {m['vision'][1]:.2f}  (moved {m['vision'][1] - d['vision'][1]:+.2f})")
    print("    -> almost all of it is LANGUAGE becoming more data-hungry, not vision becoming less.\n")


def isoflop_fit(loss_fn, budgets, n_grid):
    """The IsoFLOP procedure (Hoffmann et al., 2022), as the paper applies it:

    for each compute budget C:
        train models of several sizes N, each on D = C / (6N) tokens
        fit a parabola to loss vs log(N); its minimum is N_opt(C)
    regress log N_opt on log C; the slope is the exponent a (and b = 1 - a)
    """
    n_opts = []
    for C in budgets:
        # Choose 7 model sizes bracketing the rough optimum (+/- 0.75 decades),
        # as one does in practice after a coarse sweep.
        rough = n_grid[int(np.argmin(loss_fn(n_grid, C / (6 * n_grid), 0.0)))]
        sizes = rough * np.logspace(-0.75, 0.75, 7)
        loss = loss_fn(sizes, C / (6 * sizes))
        c2, c1, _ = np.polyfit(np.log(sizes), loss, 2)           # parabola in log-parameter space
        n_opts.append(np.exp(-c1 / (2 * c2)))
    a, _ = np.polyfit(np.log(budgets), np.log(n_opts), 1)
    return a, np.array(n_opts)


def part2(trials: int = 300):
    print("PART 2 - the IsoFLOP method on a synthetic loss surface\n")
    # L(N, D) = E + A / N^alpha + B / D^beta. For this form the true optimum
    # under 6ND = C has N_opt ~ C^(beta / (alpha + beta)), so we know the answer
    # the fit should return. We add run-to-run noise to each simulated "training
    # run" and repeat the whole fit many times to see how stable the exponent is.
    budgets = np.array([6e18, 6e19, 3e20, 6e20, 1e21])           # the paper's dense budgets
    n_grid = np.logspace(7, 11, 41)                            # coarse grid to locate each bowl
    rng = np.random.default_rng(0)
    print(f"  {'surface':<15}{'true a':>8}   fitted a (mean +/- sd over {trials} repeats) by loss noise")
    print(f"  {'':<15}{'':>8}   {'0%':>14}{'0.1%':>16}{'0.3%':>16}{'0.5%':>16}")
    for name, alpha, beta in [("language-like", 0.34, 0.30), ("vision-like", 0.34, 0.20)]:
        cells = []
        for noise in [0.0, 0.001, 0.003, 0.005]:
            fits = []
            for _ in range(trials if noise else 1):
                def loss_fn(N, D, noise=noise):
                    clean = 1.5 + 400 / N**alpha + 400 / D**beta
                    return clean * (1 + noise * rng.standard_normal(N.shape))
                fits.append(isoflop_fit(loss_fn, budgets, n_grid)[0])
            cells.append(f"{np.mean(fits):.3f} +/- {np.std(fits):.3f}")
        print(f"  {name:<15}{beta / (alpha + beta):>8.3f}   " + "".join(f"{c:>16}" for c in cells))
    print(
        "\n  Reading: on a well-behaved surface the procedure recovers the planted exponent,"
        "\n  and with 0.5% run-to-run loss noise a single exponent moves by about +/-0.01."
        "\n  So a 0.10 gap between modalities (dense) is far outside that noise, a 0.05 gap"
        "\n  (MoE) is still several standard deviations, but a 0.01 shift (vision b going"
        "\n  0.63 -> 0.64) is not distinguishable from noise. The paper reports no uncertainty"
        "\n  on its exponents; this is a synthetic illustration of how much to read into them,"
        "\n  not a measurement of the paper's actual noise.\n"
    )


if __name__ == "__main__":
    part1()
    part2()
